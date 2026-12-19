#include "l0_quant_helpers.h"

#include "core/convert.h"
#include "kernels/blas/blas.h"
#include "kernels/dense/dense.h"
#include "models/inkling2/arch.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

using namespace seppia;
using namespace seppia::test::l0;
namespace dense = seppia::kernels::dense;
namespace kq = seppia::kernels;

namespace {

constexpr int k_h = seppia::models::inkling2::k_hidden;

bool is_dp4a_gguf(weights::DenseFormat fmt, int cols) {
    using F = weights::DenseFormat;
    return (cols % 256 == 0) &&
           (fmt == F::q8_0 || fmt == F::q2_k || fmt == F::q3_k || fmt == F::q4_k ||
            fmt == F::q5_k || fmt == F::q6_k || fmt == F::iq4_xs);
}

std::vector<double> matvec_ref(const DenseMat& w, const std::vector<float>& x, int m,
                               std::vector<double>* rnd = nullptr) {
    std::vector<double> ref(sz(m, w.rows));
    if (rnd) rnd->resize(ref.size());
    for (int i = 0; i < m; ++i) {
        for (int r = 0; r < w.rows; ++r) {
            const double v = w.dot(r, &x[sz(i, w.cols)]);
            ref[sz(i, w.rows) + sz(r)] = v;
            if (rnd) (*rnd)[sz(i, w.rows) + sz(r)] = rbf(v);
        }
    }
    return ref;
}

weights::Dense repack_s8tc(const GpuContext& ctx, const DenseMat& raw, DeviceArray<uint8_t>& buf) {
    const weights::Dense rw = raw.desc();
    const std::size_t bytes = dense::s8tc_matrix_bytes(rw.format, rw.rows, rw.cols);
    SEPPIA_TEST_CHECK(bytes > 0);
    buf = DeviceArray<uint8_t>(bytes);
    dense::repack_to_s8tc(rw.data, rw.format, rw.rows, rw.cols, buf.get(), ctx.stream.get());
    weights::Dense w = rw;
    w.data = buf.get();
    w.scales = nullptr;
    w.layout = weights::DenseLayout::s8tc_16x32;
    return w;
}

struct DenseTestWs {
    gpu::Facts facts;
    gpu::Paths paths;
    DeviceArray<uint8_t> scratch;
    DeviceArray<uint32_t> counters;

    DenseTestWs(const GpuContext& ctx, int sms_override = 0, bool force_non_coop = true,
                int max_m = 8, int experts = 0, bool force_coop = false)
        : facts(ctx.facts), paths(ctx.paths), scratch(1), counters(1) {
        if (sms_override > 0) facts.sms = sms_override;
        if (force_non_coop) paths.gates_router = gpu::GatesRouterPath::non_coop;
        if (force_coop) paths.gates_router = gpu::GatesRouterPath::coop_grid;
        const dense::WorkspaceBytes wb =
            experts > 0 ? dense::workspace_bytes(facts, paths, max_m, experts)
                        : dense::workspace_bytes(facts, paths, max_m);
        const std::size_t sb =
            experts > 0 ? std::max(wb.scratch_bytes, sz(max_m, experts) * sizeof(float))
                        : wb.scratch_bytes;
        scratch = DeviceArray<uint8_t>(sb);
        counters = DeviceArray<uint32_t>(std::max<std::size_t>(wb.counter_bytes / sizeof(uint32_t), 16));
        counters.zero(ctx.stream.get());
    }

    dense::Workspace view() {
        return {scratch.get(), scratch.bytes(), counters.get(), counters.bytes()};
    }
};

struct MixBlockTable {
    std::vector<DeviceArray<float>> blocks;
    DeviceArray<uint64_t> table;

    MixBlockTable(Rng& rng, int nb, std::size_t n) : table(1) {
        std::vector<uint64_t> ptrs(sz(nb));
        blocks.reserve(sz(nb));
        for (int i = 0; i < nb; ++i) {
            blocks.emplace_back(randn(rng, n, 1.0));
            const float* p = blocks.back().get();
            std::memcpy(&ptrs[sz(i)], &p, sizeof(p));
        }
        table = DeviceArray<uint64_t>(ptrs.empty() ? std::vector<uint64_t>{0} : ptrs);
    }

    const float* const* ptr() const { return reinterpret_cast<const float* const*>(table.get()); }
};

void set_gate_weights(dense::Gates& g, const DenseMat& wd, const DenseMat& wf, const DenseMat& wg) {
    const auto wd_d = wd.desc(), wf_d = wf.desc(), wg_d = wg.desc();
    g.w_down = wd_d.data;
    g.w_forget = wf_d.data;
    g.w_gain = wg_d.data;
    g.w_down_scales = static_cast<const float*>(wd_d.scales);
    g.w_forget_scales = static_cast<const float*>(wf_d.scales);
    g.w_gain_scales = static_cast<const float*>(wg_d.scales);
    g.weight_format = wd_d.format;
}

bool check_router_parity(const char* what, const DeviceArray<int32_t>& idx_ref,
                         const DeviceArray<int32_t>& idx_got, const DeviceArray<float>& wts_ref,
                         const DeviceArray<float>& wts_got, double tol_rel, double tol_abs) {
    const bool ids_ok = (idx_ref.download() == idx_got.download());
    std::printf("%s %s: ids %s\n", ids_ok ? "PASS" : "FAIL", what, ids_ok ? "match" : "differ");
    return ids_ok && OracleCheck{what, tol_rel, tol_abs, 1.0}(wts_got.download(),
                                                              to_f64_vec(wts_ref.download()));
}

bool test_proj(const GpuContext& ctx, Rng& rng, int m, weights::DenseFormat fmt, bool full,
               bool single_input, bool zeros = true) {
    const std::vector<int> seg = proj_segments(full, single_input);
    const int nseg = static_cast<int>(seg.size() / 3);
    const int total_rows = seg[seg.size() - 2];
    const DenseMat w = make_dense(rng, total_rows, k_h, fmt, 0.03, zeros);
    const std::vector<float> x = randn_bf16(rng, sz(3, m, k_h), 1.0);
    DeviceArray<uint16_t> dx(to_bf16(x));
    DeviceArray<int> dseg(seg);
    DeviceArray<float> out(sz(m, total_rows));
    dense::proj(dx.get(), m, w.desc(), dseg.get(), nseg, out.get(), ctx.facts, ctx.paths, ctx.stream.get());
    ctx.sync();
    const auto got = out.download();
    std::vector<double> ref(got.size()), rnd(got.size());
    for (int s = 0; s < nseg; ++s) {
        for (int r = seg[sz(3 * s)]; r < seg[sz(3 * s + 1)]; ++r) {
            for (int i = 0; i < m; ++i) {
                const double v = w.dot(r, &x[sz(seg[sz(3 * s + 2)] * m + i, k_h)]);
                ref[sz(i, total_rows) + sz(r)] = v;
                rnd[sz(i, total_rows) + sz(r)] = rbf(v);
            }
        }
    }
    const auto fn = weights::name_of(fmt);
    char what[96];
    std::snprintf(what, sizeof(what), "proj M=%d %.*s %s%s", m, static_cast<int>(fn.size()), fn.data(),
                  full ? "full" : "sliding", zeros ? "" : " nozeros");
    return is_dp4a_gguf(fmt, k_h) ? check_dp4a_parity(what, got, ref)
                                  : OracleCheck{what, 1.0 / 64.0, 2e-5, 0.02}(got, ref, &rnd);
}

bool test_proj_row_map(const GpuContext& ctx, Rng& rng, int m, weights::DenseFormat fmt) {
    constexpr int src_rows = 1024, mapped_rows = 512;
    DenseMat w = make_dense(rng, src_rows, k_h, fmt, 0.03);
    std::vector<int32_t> map(mapped_rows);
    for (int r = 0; r < mapped_rows; ++r) map[sz(r)] = static_cast<int32_t>(rng.next() % src_rows);
    DeviceArray<int32_t> dmap(map);
    w.row_map = dmap.get();
    const std::vector<float> x = randn_bf16(rng, sz(3, m, k_h), 1.0);
    DeviceArray<uint16_t> dx(to_bf16(x));
    DeviceArray<int> dseg(std::vector<int>{0, mapped_rows, 0});
    DeviceArray<float> out(sz(m, mapped_rows));
    dense::proj(dx.get(), m, w.desc(mapped_rows), dseg.get(), 1, out.get(), ctx.facts, ctx.paths,
                ctx.stream.get());
    ctx.sync();
    const auto got = out.download();
    std::vector<double> ref(got.size()), rnd(got.size());
    for (int r = 0; r < mapped_rows; ++r) {
        for (int i = 0; i < m; ++i) {
            const double v = w.dot(map[sz(r)], &x[sz(i, k_h)]);
            ref[sz(i, mapped_rows) + sz(r)] = v;
            rnd[sz(i, mapped_rows) + sz(r)] = rbf(v);
        }
    }
    const auto fn = weights::name_of(fmt);
    char what[64];
    std::snprintf(what, sizeof(what), "proj row_map M=%d %.*s", m, static_cast<int>(fn.size()), fn.data());
    return is_dp4a_gguf(fmt, k_h) ? check_dp4a_parity(what, got, ref)
                                  : OracleCheck{what, 1.0 / 64.0, 2e-5, 0.02}(got, ref, &rnd);
}

bool test_gemv_any(const GpuContext& ctx, Rng& rng, int m, int rows, int k, weights::DenseFormat fmt,
                   bool bf16_out, double sd = 0.04, double x_sd = 1.0, double tol_override = 0.0) {
    const DenseMat w = make_dense(rng, rows, k, fmt, sd);
    const std::vector<float> x = randn_bf16(rng, sz(m, k), x_sd);
    DeviceArray<uint16_t> dx(to_bf16(x));
    std::vector<float> got;
    if (bf16_out) {
        DeviceArray<uint16_t> out(sz(m, rows));
        SEPPIA_TEST_CHECK(dense::supports_gemv(w.desc(), m));
        dense::gemv_bf16(dx.get(), m, k, w.desc(), out.get(), ctx.facts, ctx.paths, ctx.stream.get());
        ctx.sync();
        got = bf16_download(out);
    } else {
        DeviceArray<float> out(sz(m, rows));
        dense::gemv(dx.get(), m, k, w.desc(), out.get(), ctx.facts, ctx.paths, ctx.stream.get());
        ctx.sync();
        got = out.download();
    }
    std::vector<double> rnd;
    const std::vector<double> ref = matvec_ref(w, x, m, &rnd);
    const auto fn = weights::name_of(fmt);
    char what[80];
    std::snprintf(what, sizeof(what), "%s M=%d [%d,%d] %.*s", bf16_out ? "gemv_bf16" : "gemv", m,
                  rows, k, static_cast<int>(fn.size()), fn.data());
    if (is_dp4a_gguf(fmt, k)) return check_dp4a_parity(what, got, ref);
    const double tol = tol_override > 0.0 ? tol_override : (1.0 / 64.0);
    return OracleCheck{what, tol, 2e-5, 0.02}(got, ref, &rnd);
}

bool test_dequant_and_quantize(const GpuContext& ctx, Rng& rng, weights::DenseFormat fmt) {
    constexpr int rows = 32, cols = 512;
    const DenseMat w = make_dense(rng, rows, cols, fmt, 0.05);
    DeviceArray<uint16_t> out(sz(rows, cols));
    dense::dequant_rows(w.desc(), out.get(), ctx.stream.get());
    ctx.sync();
    std::vector<double> rnd(w.ref_vals.size());
    for (std::size_t i = 0; i < rnd.size(); ++i) rnd[i] = rbf(w.ref_vals[i]);
    const auto fn = weights::name_of(fmt);
    char what[64];
    std::snprintf(what, sizeof(what), "dequant_rows %.*s", static_cast<int>(fn.size()), fn.data());
    bool ok = OracleCheck{what, 1.0 / 128.0, 1e-5, 0.01}(bf16_download(out), w.ref_vals, &rnd);

    if (fmt == weights::DenseFormat::fp8 || fmt == weights::DenseFormat::int8) {
        const bool is_fp8 = (fmt == weights::DenseFormat::fp8);
        const std::vector<float> src = randn_bf16(rng, sz(rows, cols), 0.04);
        DeviceArray<uint16_t> dsrc(to_bf16(src));
        DeviceArray<uint8_t> dq(sz(rows, cols));
        DeviceArray<float> ds(rows);
        if (is_fp8) dense::quantize_fp8_rows(dsrc.get(), rows, cols, dq.get(), ds.get(), ctx.stream.get());
        else dense::quantize_int8_rows(dsrc.get(), rows, cols, dq.get(), ds.get(), ctx.stream.get());
        ctx.sync();
        const auto gq = dq.download();
        const auto gs = ds.download();
        std::size_t bad = 0;
        for (int r = 0; r < rows; ++r) {
            float amax = 0.0f;
            for (int c = 0; c < cols; ++c) amax = std::max(amax, std::fabs(src[sz(r, cols) + sz(c)]));
            const float sc = amax / (is_fp8 ? 448.0f : 127.0f);
            if (gs[sz(r)] != sc) ++bad;
            if (is_fp8) {
                for (int c = 0; c < cols; ++c) {
                    const uint8_t want = sc > 0.0f ? f32_to_e4m3(src[sz(r, cols) + sz(c)] / sc) : 0;
                    if (gq[sz(r, cols) + sz(c)] != want) ++bad;
                }
            } else {
                for (int c = 0; c < cols; c += 4) {
                    int want[4];
                    for (int j = 0; j < 4; ++j) {
                        want[j] = sc > 0.0f
                                      ? static_cast<int>(std::clamp(
                                            std::nearbyint(src[sz(r, cols) + sz(c + j)] / sc),
                                            -127.0f, 127.0f))
                                      : 0;
                    }
                    uint8_t packed[4];
                    pack_int8_sm(want, packed);
                    for (int j = 0; j < 4; ++j) if (gq[sz(r, cols) + sz(c + j)] != packed[j]) ++bad;
                }
            }
        }
        std::printf("%s quantize_%s_rows: %zu mismatches\n", bad == 0 ? "PASS" : "FAIL",
                    is_fp8 ? "fp8" : "int8", bad);
        ok &= (bad == 0);
    }
    return ok;
}

bool test_dequant_fp8_rows(const GpuContext& ctx, Rng& rng, weights::DenseFormat fmt,
                           int rows = 70, int cols = 512) {
    const DenseMat w = make_dense(rng, rows, cols, fmt, 0.05);
    DeviceArray<uint8_t> d_fp8(sz(rows, cols));
    DeviceArray<float> d_fp8_s(rows);
    dense::dequant_fp8_rows(w.desc(), d_fp8.get(), d_fp8_s.get(), ctx.stream.get());
    ctx.sync();
    const auto h_fp8 = d_fp8.download();
    const auto h_fp8_s = d_fp8_s.download();
    std::vector<float> got_fp8(w.ref_vals.size());
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            const std::size_t idx = sz(r, cols) + sz(c);
            got_fp8[idx] = fp8_e4m3_to_f32(h_fp8[idx]) * h_fp8_s[sz(r)];
        }
    }
    const auto fn = weights::name_of(fmt);
    char what[96];
    std::snprintf(what, sizeof(what), "dequant_fp8_rows %.*s %dx%d", static_cast<int>(fn.size()),
                  fn.data(), rows, cols);
    return OracleCheck{what, 0.1, 0.06, 0.05}(got_fp8, w.ref_vals);
}

struct MixCase {
    int nb = 0;
    int q = 1;
    bool base = true;
    bool write = true;
    edit::AblationKind abl = edit::AblationKind::none;
    float abl_offset = 0.0f;
    float det_thresh = 0.0f;
    float steer_alpha = 0.0f;
    bool bf16 = true;
    bool f32 = false;
    bool partial = false;
    bool side = false;
};

bool test_mix(const GpuContext& ctx, Rng& rng, int m, const MixCase& c) {
    const std::size_t n = sz(m, k_h);
    std::vector<std::vector<float>> blocks;
    std::vector<DeviceArray<float>> dblocks;
    std::vector<uint64_t> ptr_bits(sz(c.nb));
    for (int i = 0; i < c.nb; ++i) {
        blocks.push_back(randn(rng, n, rng.uniform(0.5, 2.5)));
        dblocks.emplace_back(blocks.back());
        const float* p = dblocks.back().get();
        std::memcpy(&ptr_bits[sz(i)], &p, sizeof(p));
    }
    DeviceArray<uint64_t> table(ptr_bits.empty() ? std::vector<uint64_t>{0} : ptr_bits);

    const std::vector<float> base = randn(rng, n, 1.0), write = randn(rng, n, 0.7);
    std::vector<float> r = randn(rng, k_h, 1.0);
    double rn = 0.0;
    for (float v : r) rn += static_cast<double>(v) * v;
    for (float& v : r) v = static_cast<float>(v / std::sqrt(rn));
    const std::vector<float> det = randn(rng, k_h, 0.05), steer = randn(rng, k_h, 0.4);
    const float abl_floor =
        (c.abl == edit::AblationKind::gated) ? 0.0f : std::numeric_limits<float>::lowest();
    const std::vector<float> params = {0.8f, c.abl_offset, abl_floor, c.det_thresh};
    const std::vector<float> q = randn(rng, sz(c.q, k_h), 0.05),
                             nw = randn(rng, sz(c.q, k_h), 0.1, 1.0),
                             csrc = randn(rng, sz(m, 3, k_h), 1.0);

    DeviceArray<float> dbase(base), dwrite(write), dr(r), ddet(det), dsteer(steer), dparams(params),
        dq(q), dnw(nw), dpart(n), dof(sz(c.q) * n), dcsrc(csrc), dcdst(sz(m, 2, 1024));
    DeviceArray<uint16_t> dob(sz(c.q) * n), dnew16(sz(m, 2, k_h)), dcopy16(sz(m, 2, k_h));

    dense::Mix args{};
    args.blocks = c.nb ? reinterpret_cast<const float* const*>(table.get()) : nullptr;
    args.nblocks = c.nb;
    args.base = c.base ? dbase.get() : nullptr;
    args.write = c.write ? dwrite.get() : nullptr;
    args.visit.ablation = c.abl;
    if (c.abl != edit::AblationKind::none) {
        args.visit.ablation_dir = dr.get();
        args.visit.ablation_params = dparams.get();
        if (c.abl == edit::AblationKind::detected) args.visit.ablation_detector = ddet.get();
    }
    if (c.steer_alpha != 0.0f) {
        args.visit.steer_vec = dsteer.get();
        args.visit.steer_alpha = c.steer_alpha;
    }
    const bool skip = (c.nb == 0 && c.q == 1);
    args.partial_out = c.partial ? dpart.get() : nullptr;
    args.queries = skip ? nullptr : dq.get();
    args.queries_count = c.q;
    args.norm_w = dnw.get();
    args.out_bf16 = c.bf16 ? dob.get() : nullptr;
    args.out_f32 = c.f32 ? dof.get() : nullptr;
    args.m = m;
    const bool copy_out = c.side && c.bf16 && c.q == 1;
    if (c.side) {
        args.new_bf16 = dnew16.get() + k_h;
        args.new_bf16_stride = 2 * k_h;
        if (copy_out) { args.out_copy = dcopy16.get(); args.out_copy_stride = 2 * k_h; }
        args.copies[0] = {dcsrc.get() + 400, 3 * k_h, dcdst.get(), 1024, 1024};
        args.copies[1] = {dcsrc.get() + 4000, 3 * k_h, dcdst.get() + sz(m, 1024), 1024, 1024};
    }
    dense::mix(args, ctx.paths, ctx.stream.get());
    ctx.sync();

    std::vector<double> ref_nw(n), ref_f32(sz(c.q) * n), ref_b(sz(c.q) * n), ref_br(sz(c.q) * n);
    for (int i = 0; i < m; ++i) {
        const float* y = &write[sz(i, k_h)];
        double d = 0.0, dd = 0.0;
        for (int k = 0; k < k_h; ++k) { d += static_cast<double>(y[k]) * r[sz(k)]; dd += static_cast<double>(y[k]) * det[sz(k)]; }
        double coeff = 0.0;
        if (c.abl == edit::AblationKind::plain || c.abl == edit::AblationKind::gated ||
            (c.abl == edit::AblationKind::detected && dd > static_cast<double>(params[3]))) {
            coeff = params[0] * std::max(d - static_cast<double>(params[1]), static_cast<double>(params[2]));
        }
        for (int k = 0; k < k_h; ++k) {
            double v = c.base ? base[sz(i, k_h) + sz(k)] : 0.0;
            if (c.write) v += (c.abl != edit::AblationKind::none) ? (y[k] - coeff * r[sz(k)]) : y[k];
            if (c.steer_alpha != 0.0f) v += static_cast<double>(c.steer_alpha) * steer[sz(k)];
            ref_nw[sz(i, k_h) + sz(k)] = v;
        }
        std::vector<const double*> states;
        std::vector<std::vector<double>> blk(sz(c.nb));
        for (int b = 0; b < c.nb; ++b) {
            blk[sz(b)].assign(blocks[sz(b)].begin() + static_cast<std::ptrdiff_t>(sz(i, k_h)),
                              blocks[sz(b)].begin() + static_cast<std::ptrdiff_t>(sz(i + 1, k_h)));
            states.push_back(blk[sz(b)].data());
        }
        states.push_back(&ref_nw[sz(i, k_h)]);
        for (int j = 0; j < c.q; ++j) {
            std::vector<double> mixv(k_h, 0.0);
            if (skip) {
                std::copy_n(&ref_nw[sz(i, k_h)], k_h, mixv.data());
            } else {
                const int ns = static_cast<int>(states.size());
                std::vector<double> rinv(sz(ns)), lg(sz(ns));
                double mx = -1e300;
                for (int s = 0; s < ns; ++s) {
                    double ss = 0.0, dq_sum = 0.0;
                    for (int k = 0; k < k_h; ++k) {
                        ss += states[sz(s)][k] * states[sz(s)][k];
                        dq_sum += static_cast<double>(q[sz(j, k_h) + sz(k)]) * states[sz(s)][k];
                    }
                    rinv[sz(s)] = 1.0 / std::sqrt(ss / k_h + 1e-6);
                    lg[sz(s)] = dq_sum * rinv[sz(s)] / 48.0;
                    mx = std::max(mx, lg[sz(s)]);
                }
                double den = 0.0;
                for (double& l : lg) { l = std::exp(l - mx); den += l; }
                for (int k = 0; k < k_h; ++k) {
                    double ssum = 0.0;
                    for (int s = 0; s < ns; ++s) ssum += (lg[sz(s)] / den) * states[sz(s)][k] * rinv[sz(s)];
                    mixv[sz(k)] = ssum;
                }
            }
            double ss = 0.0;
            for (double v : mixv) ss += v * v;
            const double ri = 1.0 / std::sqrt(ss / k_h + 1e-6);
            for (int k = 0; k < k_h; ++k) {
                const std::size_t o = sz(j * m + i, k_h) + sz(k);
                ref_f32[o] = mixv[sz(k)];
                ref_b[o] = mixv[sz(k)] * ri * nw[sz(j, k_h) + sz(k)];
                ref_br[o] = rbf(ref_b[o]);
            }
        }
    }
    bool ok = true;
    if (c.partial) ok &= OracleCheck{"mix partial", 1e-5, 1e-5, 1.0}(dpart.download(), ref_nw);
    if (c.f32) ok &= OracleCheck{"mix f32", 1e-4, 1e-5, 1.0}(dof.download(), ref_f32);
    if (c.bf16) ok &= OracleCheck{"mix bf16", 1.0 / 128.0, 1e-5, 0.01}(bf16_download(dob), ref_b, &ref_br);
    if (c.side) {
        const auto gn = bf16_download(dnew16), gc = bf16_download(dcopy16), gb = bf16_download(dob),
                   gd = dcdst.download();
        std::size_t bad = 0;
        for (int i = 0; i < m; ++i) {
            for (int k = 0; k < k_h; ++k) {
                if (gn[sz(i, 2 * k_h) + sz(k)] != 0.0f) ++bad;
                if (copy_out && gc[sz(i, 2 * k_h) + sz(k)] != gb[sz(i, k_h) + sz(k)]) ++bad;
            }
            for (int k = 0; k < 1024; ++k) {
                if (gd[sz(i, 1024) + sz(k)] != csrc[sz(i, 3 * k_h) + 400 + sz(k)]) ++bad;
                if (gd[sz(m + i, 1024) + sz(k)] != csrc[sz(i, 3 * k_h) + 4000 + sz(k)]) ++bad;
            }
        }
        ok &= (bad == 0);
    }
    return ok;
}

bool test_gates(const GpuContext& ctx, Rng& rng, int g_cnt, int m, bool h_shared,
                int sms_override = 0, weights::DenseFormat fmt = weights::DenseFormat::bf16,
                bool force_coop = false) {
    const std::size_t n = sz(g_cnt, m, k_h);
    const std::vector<float> h = randn(rng, h_shared ? sz(m, k_h) : n, 1.0), msg = randn(rng, n, 1.0);
    const DenseMat wd_m = make_dense(rng, g_cnt * 64, 2 * k_h, fmt, 0.02),
                   wf_m = make_dense(rng, g_cnt * k_h, 64, fmt, 0.1),
                   wg_m = make_dense(rng, g_cnt * k_h, 64, fmt, 0.1);
    const std::vector<float> nw = randn(rng, sz(g_cnt, k_h), 0.1, 1.0);
    DeviceArray<float> dh(h), dm(msg), dnw(nw), dof(n);
    DeviceArray<uint16_t> dob(n);
    DenseTestWs ws(ctx, sms_override, false, 8, 0, force_coop);

    dense::Gates args{};
    args.h = dh.get();
    args.h_shared = h_shared;
    args.msg = dm.get();
    args.num_gates = g_cnt;
    args.m = m;
    set_gate_weights(args, wd_m, wf_m, wg_m);
    args.norm_w = dnw.get();
    args.out_bf16 = dob.get();
    args.out_f32 = dof.get();
    args.workspace = ws.view();
    dense::gates(args, ws.facts, ws.paths, ctx.stream.get());
    ctx.sync();

    const auto got_gated = dof.download();
    std::vector<double> gated(n), gated_ref(n), out(n), outr(n);
    for (int g = 0; g < g_cnt; ++g) {
        for (int i = 0; i < m; ++i) {
            const float* hv = &h[sz((h_shared ? 0 : g) * m + i, k_h)];
            const float* mv = &msg[sz(g * m + i, k_h)];
            double sh = 0.0, sm = 0.0;
            for (int k = 0; k < k_h; ++k) { sh += static_cast<double>(hv[k]) * hv[k]; sm += static_cast<double>(mv[k]) * mv[k]; }
            const double rh = 1.0 / std::sqrt(sh / k_h + 1e-6), rm = 1.0 / std::sqrt(sm / k_h + 1e-6);
            std::vector<double> xs(2 * k_h), xs_lo(2 * k_h), xs_hi(2 * k_h), gd(64), gd_lo(64), gd_hi(64);
            for (int k = 0; k < k_h; ++k) {
                xs[sz(k)] = rbf(hv[k] * rh);
                std::tie(xs_lo[sz(k)], xs_hi[sz(k)]) = bf16_tie_pair(hv[k] * rh);
                xs[sz(k_h + k)] = rbf(mv[k] * rm);
                std::tie(xs_lo[sz(k_h + k)], xs_hi[sz(k_h + k)]) = bf16_tie_pair(mv[k] * rm);
            }
            for (int d = 0; d < 64; ++d) {
                double s = 0.0, s_lo = 0.0, s_hi = 0.0;
                for (int k = 0; k < 2 * k_h; ++k) {
                    const double w = wd_m.ref_vals[sz(g * 64 + d, 2 * k_h) + sz(k)];
                    s += w * xs[sz(k)];
                    s_lo += std::min(w * xs_lo[sz(k)], w * xs_hi[sz(k)]);
                    s_hi += std::max(w * xs_lo[sz(k)], w * xs_hi[sz(k)]);
                }
                gd[sz(d)] = rbf(s);
                gd_lo[sz(d)] = bf16_tie_pair(s_lo).first;
                gd_hi[sz(d)] = bf16_tie_pair(s_hi).second;
            }
            double ss = 0.0;
            for (int c = 0; c < k_h; ++c) {
                double df = 0.0, df_lo = 0.0, df_hi = 0.0, dg = 0.0, dg_lo = 0.0, dg_hi = 0.0;
                for (int d = 0; d < 64; ++d) {
                    const double wfv = wf_m.ref_vals[sz(g * k_h + c, 64) + sz(d)];
                    const double wgv = wg_m.ref_vals[sz(g * k_h + c, 64) + sz(d)];
                    df += wfv * gd[sz(d)];
                    df_lo += std::min(wfv * gd_lo[sz(d)], wfv * gd_hi[sz(d)]);
                    df_hi += std::max(wfv * gd_lo[sz(d)], wfv * gd_hi[sz(d)]);
                    dg += wgv * gd[sz(d)];
                    dg_lo += std::min(wgv * gd_lo[sz(d)], wgv * gd_hi[sz(d)]);
                    dg_hi += std::max(wgv * gd_lo[sz(d)], wgv * gd_hi[sz(d)]);
                }
                const double v = (1.0 - std::tanh(df)) * hv[c] + std::tanh(dg) * mv[c];
                const double v_lo = std::min((1.0 - std::tanh(df_lo)) * hv[c], (1.0 - std::tanh(df_hi)) * hv[c]) +
                                    std::min(std::tanh(dg_lo) * mv[c], std::tanh(dg_hi) * mv[c]);
                const double v_hi = std::max((1.0 - std::tanh(df_lo)) * hv[c], (1.0 - std::tanh(df_hi)) * hv[c]) +
                                    std::max(std::tanh(dg_lo) * mv[c], std::tanh(dg_hi) * mv[c]);
                const std::size_t o = sz(g * m + i, k_h) + sz(c);
                gated[o] = v;
                gated_ref[o] = std::clamp(static_cast<double>(got_gated[o]), v_lo, v_hi);
                ss += v * v;
            }
            const double r = 1.0 / std::sqrt(ss / k_h + 1e-6);
            for (int c = 0; c < k_h; ++c) {
                const std::size_t o = sz(g * m + i, k_h) + sz(c);
                out[o] = gated[o] * r * nw[sz(g, k_h) + sz(c)];
                outr[o] = rbf(out[o]);
            }
        }
    }
    const auto fn = weights::name_of(fmt);
    char tag_g[96], tag_o[96];
    std::snprintf(tag_g, sizeof(tag_g), "gates gated g=%d m=%d %.*s%s", g_cnt, m,
                  static_cast<int>(fn.size()), fn.data(), force_coop ? " coop" : "");
    std::snprintf(tag_o, sizeof(tag_o), "gates out g=%d m=%d %.*s%s", g_cnt, m,
                  static_cast<int>(fn.size()), fn.data(), force_coop ? " coop" : "");
    return OracleCheck{tag_g, 2e-3, 2e-3, 1.0}(got_gated, gated_ref) &&
           OracleCheck{tag_o, 1.0 / 64.0, 4e-3, 0.05}(bf16_download(dob), out, &outr);
}

bool test_router(const GpuContext& ctx, Rng& rng, int m, int hidden, int experts, int top_k,
                 bool use_softmax, bool ties, bool non_coop = false, bool with_extra = false,
                 bool repeat_m1 = false, int sms_override = 0) {
    std::vector<float> x = randn_bf16(rng, sz(m, hidden), use_softmax ? 0.5 : 1.0);
    std::vector<float> w = randn_bf16(rng, sz(experts, hidden), use_softmax ? 0.05 : 0.02);
    std::vector<float> bias = use_softmax ? std::vector<float>{} : randn(rng, sz(experts), 0.1);
    std::vector<float> ew = with_extra ? randn_bf16(rng, sz(hidden), 0.05) : std::vector<float>{};
    if (ties) {
        if (use_softmax) {
            std::fill(x.begin(), x.end(), 1.0f);
            std::fill(w.begin(), w.end(), 0.0f);
            for (int e : {0, 7, 31, 32, 33, 64, 128, 191, 255}) {
                if (e < experts) w[sz(e, hidden)] = 2.0f;
            }
        } else {
            const int groups[2][4] = {{5, 40, 41, 127}, {0, 63, 64, 100}};
            for (int g = 0; g < 2; ++g) {
                for (int k = 1; k < 4; ++k) {
                    std::copy_n(&w[sz(groups[g][0], hidden)], hidden, &w[sz(groups[g][k], hidden)]);
                    bias[sz(groups[g][k])] = bias[sz(groups[g][0])];
                }
            }
            for (int k = 0; k < 4; ++k) { bias[sz(groups[0][k])] = 2.0f; bias[sz(groups[1][k])] = 1.5f; }
            bias[50] = 2.5f;
        }
    }

    DeviceArray<uint16_t> dx(to_bf16(x)), dw(to_bf16(w));
    DeviceArray<uint16_t> dew(with_extra ? to_bf16(ew) : std::vector<uint16_t>{}), dex(with_extra ? m : 0);
    DeviceArray<float> db(bias), wts(sz(m, top_k));
    DeviceArray<int32_t> idx(sz(m, top_k));
    DenseTestWs ws(ctx, sms_override, non_coop, std::max(8, m), use_softmax ? experts : 0);

    dense::Router args{};
    args.x_bf16 = dx.get();
    args.m = m;
    args.w_bf16 = dw.get();
    args.bias = use_softmax ? nullptr : db.get();
    args.idx = idx.get();
    args.wts = wts.get();
    args.hidden = hidden;
    args.experts = experts;
    args.top_k = top_k;
    args.score = use_softmax ? RouterScore::softmax : RouterScore::sigmoid;
    args.workspace = ws.view();
    if (with_extra) { args.extra_row_w_bf16 = dew.get(); args.extra_row_out_bf16 = dex.get(); }
    dense::router(args, ws.facts, ws.paths, ctx.stream.get());
    if (repeat_m1) {
        if (m > 1) {
            dense::Router m1_args = args;
            m1_args.m = 1;
            dense::router(m1_args, ws.facts, ws.paths, ctx.stream.get());
        }
        dense::router(args, ws.facts, ws.paths, ctx.stream.get());
    }
    ctx.sync();

    const auto gi = idx.download();
    const auto gw = wts.download();
    bool ok = true;
    std::vector<double> rw(gw.size());
    for (int i = 0; i < m; ++i) {
        std::vector<double> logits(sz(experts)), prob(sz(experts)), score(sz(experts));
        double max_l = -std::numeric_limits<double>::infinity();
        for (int e = 0; e < experts; ++e) {
            double l = 0.0;
            for (int k = 0; k < hidden; ++k) l += static_cast<double>(w[sz(e, hidden) + sz(k)]) * x[sz(i, hidden) + sz(k)];
            logits[sz(e)] = l;
            max_l = std::max(max_l, l);
        }
        if (use_softmax) {
            double sp = 0.0;
            for (int e = 0; e < experts; ++e) { prob[sz(e)] = std::exp(logits[sz(e)] - max_l); sp += prob[sz(e)]; }
            for (int e = 0; e < experts; ++e) { prob[sz(e)] /= sp; score[sz(e)] = prob[sz(e)]; }
        } else {
            for (int e = 0; e < experts; ++e) {
                prob[sz(e)] = 1.0 / (1.0 + std::exp(-logits[sz(e)]));
                score[sz(e)] = prob[sz(e)] + bias[sz(e)];
            }
        }
        std::vector<int> order(sz(experts));
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return score[sz(a)] > score[sz(b)]; });
        double top_sum = 0.0;
        for (int r = 0; r < top_k; ++r) top_sum += prob[sz(order[sz(r)])];
        const double scale = use_softmax ? (1.0 / top_sum) : (8.0 / (top_sum + 1e-20));
        for (int r = 0; r < top_k; ++r) {
            const std::size_t off = sz(i, top_k) + sz(r);
            if (gi[off] != order[sz(r)]) ok = false;
            rw[off] = prob[sz(order[sz(r)])] * scale;
        }
    }
    char what[96];
    std::snprintf(what, sizeof(what), "router %s M=%d E=%d K=%d topk=%d%s%s",
                  use_softmax ? (repeat_m1 ? "fused" : "softmax") : "non_coop", m, experts, hidden,
                  top_k, ties ? " ties" : "", with_extra ? " +extra" : "");
    std::printf("%s %s: ids %s\n", ok ? "PASS" : "FAIL", what, ok ? "match" : "differ");
    ok &= OracleCheck{what, use_softmax ? 1e-4 : 1e-5, use_softmax ? 1e-5 : 1e-6, 1.0}(gw, rw);
    if (with_extra) {
        std::vector<double> rex(sz(m)), rnd(sz(m));
        for (int i = 0; i < m; ++i) {
            double s = 0.0;
            for (int k = 0; k < hidden; ++k) s += static_cast<double>(ew[sz(k)]) * x[sz(i, hidden) + sz(k)];
            rex[sz(i)] = s;
            rnd[sz(i)] = rbf(s);
        }
        ok &= OracleCheck{"router extra row", 1.0 / 64.0, 2e-5, 0.02}(bf16_download(dex), rex, &rnd);
    }
    return ok;
}

bool test_router_softmax_nonfinite(const GpuContext& ctx) {
    struct Case { int m, hidden, experts, top_k; bool check_tie_row3; };
    const Case cases[] = {{2, 64, 128, 8, false}, {2, 64, 128, 12, false},
                          {2, 64, 320, 8, false}, {4, 2048, 256, 8, true}};
    bool ok = true;
    for (const Case& tc : cases) {
        std::vector<uint16_t> hx(sz(tc.m, tc.hidden), uint16_t{0x3F80u});
        std::fill_n(hx.begin(), tc.hidden, uint16_t{0x7FC0u});
        std::fill_n(hx.begin() + tc.hidden, tc.hidden, uint16_t{0x7F80u});
        if (tc.m >= 3) std::fill_n(hx.begin() + 2 * tc.hidden, tc.hidden, uint16_t{0xFF80u});
        DeviceArray<uint16_t> dx(hx), dw(std::vector<uint16_t>(sz(tc.experts, tc.hidden), uint16_t{0x3F80u}));
        DeviceArray<int32_t> idx(sz(tc.m, tc.top_k));
        DeviceArray<float> wts(sz(tc.m, tc.top_k));
        DenseTestWs ws(ctx, 0, false, tc.m, tc.experts);

        dense::Router args{};
        args.x_bf16 = dx.get();
        args.m = tc.m;
        args.w_bf16 = dw.get();
        args.idx = idx.get();
        args.wts = wts.get();
        args.hidden = tc.hidden;
        args.experts = tc.experts;
        args.top_k = tc.top_k;
        args.score = RouterScore::softmax;
        args.workspace = ws.view();
        dense::router(args, ws.facts, ws.paths, ctx.stream.get());
        SEPPIA_TEST_EQ(cudaStreamSynchronize(ctx.stream.get()), cudaSuccess);

        const auto gi = idx.download();
        const auto gw = wts.download();
        bool case_ok = true;
        for (int i = 0; i < tc.m; ++i) {
            std::vector<uint8_t> seen(sz(tc.experts), 0);
            for (int r = 0; r < tc.top_k; ++r) {
                const std::size_t off = sz(i, tc.top_k) + sz(r);
                const int32_t id = gi[off];
                if (id < 0 || id >= tc.experts || seen[sz(id)] != 0) case_ok = false;
                else seen[sz(id)] = 1;
                if (!std::isfinite(gw[off]) || gw[off] < 0.0f) case_ok = false;
            }
        }
        if (tc.check_tie_row3) {
            for (int r = 0; r < tc.top_k; ++r) {
                const std::size_t off = sz(3, tc.top_k) + sz(r);
                if (gi[off] != r || std::fabs(gw[off] - 0.125f) > 1e-5f) case_ok = false;
            }
        }
        std::printf("%s router softmax nonfinite E=%d K=%d\n", case_ok ? "PASS" : "FAIL",
                    tc.experts, tc.top_k);
        ok &= case_ok;
    }
    return ok;
}

bool test_proj_conv(const GpuContext& ctx, Rng& rng, int m, weights::DenseFormat fmt,
                    int sms_override = 0) {
    constexpr int k_in = 3072;
    const DenseMat w = make_dense(rng, k_h, k_in, fmt, 0.03);
    const std::vector<float> x = randn_bf16(rng, sz(m, k_in), 1.0), cw = randn(rng, sz(k_h, 4), 0.2),
                             st0 = randn(rng, sz(3, k_h), 0.5);
    DeviceArray<uint16_t> dx(to_bf16(x));
    DeviceArray<float> dcw(cw), dst(st0), dout(sz(m, k_h)), dhist(sz(m, k_h));
    gpu::Facts facts = ctx.facts;
    if (sms_override > 0) facts.sms = sms_override;
    dense::proj_conv(dx.get(), m, w.desc(), dcw.get(), dst.get(), dout.get(), dhist.get(), facts,
                     ctx.paths, ctx.stream.get());
    ctx.sync();
    std::vector<double> ref_out(sz(m, k_h)), ref_st(sz(3, k_h));
    const double inv_sqrt5 = 1.0 / std::sqrt(5.0);
    for (int c = 0; c < k_h; ++c) {
        std::vector<double> ext(sz(m + 3));
        for (int j = 0; j < 3; ++j) ext[sz(j)] = st0[sz(j, k_h) + sz(c)];
        for (int i = 0; i < m; ++i) ext[sz(3 + i)] = rbf(w.dot(c, &x[sz(i, k_in)]));
        for (int i = 0; i < m; ++i) {
            double s = 0.0;
            for (int j = 0; j < 4; ++j) s += cw[sz(c, 4) + sz(j)] * ext[sz(i + j)];
            ref_out[sz(i, k_h) + sz(c)] = (s + ext[sz(3 + i)]) * inv_sqrt5;
        }
        for (int j = 0; j < 3; ++j) ref_st[sz(j, k_h) + sz(c)] = ext[sz(m + j)];
    }
    const auto fn = weights::name_of(fmt);
    char what[96];
    std::snprintf(what, sizeof(what), "proj_conv M=%d sms=%d %.*s", m, facts.sms,
                  static_cast<int>(fn.size()), fn.data());
    return OracleCheck{what, 1.0 / 32.0, 4e-3, 0.05}(dout.download(), ref_out) &&
           OracleCheck{"proj_conv state", 1.0 / 32.0, 4e-3, 0.05}(dst.download(), ref_st);
}

bool test_mix_router_fused(const GpuContext& ctx, Rng& rng, int m, int nb, int sms_override = 0) {
    const std::size_t n = sz(m, k_h);
    const MixBlockTable tbl(rng, nb, n);
    DeviceArray<float> dbase(randn(rng, n, 1.0)), dwrite(randn(rng, n, 0.7)),
        dq(randn(rng, k_h, 0.05)), dnw(randn(rng, k_h, 0.1, 1.0)),
        dbias(randn(rng, seppia::models::inkling2::k_experts, 0.1)),
        wts_ref(sz(m, 8)), wts_got(sz(m, 8));
    DeviceArray<uint16_t> dw(to_bf16(randn_bf16(rng, sz(seppia::models::inkling2::k_experts, k_h), 0.02))),
        out_ref(n), out_got(n);
    DeviceArray<int32_t> idx_ref(sz(m, 8)), idx_got(sz(m, 8));
    DenseTestWs ws(ctx, sms_override);

    dense::Mix ma{};
    ma.blocks = tbl.ptr(); ma.nblocks = nb; ma.base = dbase.get(); ma.write = dwrite.get();
    ma.queries = dq.get(); ma.queries_count = 1; ma.norm_w = dnw.get(); ma.out_bf16 = out_ref.get(); ma.m = m;
    dense::Router rt{};
    rt.x_bf16 = out_ref.get(); rt.m = m; rt.w_bf16 = dw.get(); rt.bias = dbias.get();
    rt.idx = idx_ref.get(); rt.wts = wts_ref.get(); rt.workspace = ws.view();

    dense::mix(ma, ws.paths, ctx.stream.get());
    dense::router(rt, ws.facts, ws.paths, ctx.stream.get());
    ma.out_bf16 = out_got.get(); rt.x_bf16 = out_got.get(); rt.idx = idx_got.get(); rt.wts = wts_got.get();
    dense::mix_router(ma, rt, ws.facts, ws.paths, ctx.stream.get());
    ctx.sync();
    char what[96];
    std::snprintf(what, sizeof(what), "mix_router M=%d nb=%d sms=%d", m, nb, ws.facts.sms);
    return check_router_parity(what, idx_ref, idx_got, wts_ref, wts_got, 1e-4, 1e-5);
}

bool test_mix_gate_router_fused(const GpuContext& ctx, Rng& rng, int m, int nb,
                                int sms_override = 0,
                                weights::DenseFormat fmt = weights::DenseFormat::bf16) {
    const std::size_t n = sz(m, k_h);
    const MixBlockTable tbl(rng, nb, n);
    DeviceArray<float> dbase(randn(rng, n, 1.0)), dwrite(randn(rng, n, 0.7)), dmsg(randn(rng, n, 1.0)),
        dq(randn(rng, k_h, 0.05)), dnw(randn(rng, k_h, 0.1, 1.0)),
        dbias(randn(rng, seppia::models::inkling2::k_experts, 0.1)),
        mix_ref(n), mix_got(n), wts_ref(sz(m, 8)), wts_got(sz(m, 8));
    const DenseMat wd_m = make_dense(rng, 64, 2 * k_h, fmt, 0.02),
                   wf_m = make_dense(rng, k_h, 64, fmt, 0.1),
                   wg_m = make_dense(rng, k_h, 64, fmt, 0.1);
    DeviceArray<uint16_t> drw(to_bf16(randn_bf16(rng, sz(seppia::models::inkling2::k_experts, k_h), 0.02))),
        xm_ref(n), xm_got(n);
    DeviceArray<int32_t> idx_ref(sz(m, 8)), idx_got(sz(m, 8));
    DenseTestWs ws(ctx, sms_override);

    dense::Mix ma{};
    ma.blocks = tbl.ptr(); ma.nblocks = nb; ma.base = dbase.get(); ma.write = dwrite.get();
    ma.queries = dq.get(); ma.queries_count = 1; ma.out_f32 = mix_ref.get(); ma.m = m;
    dense::Gates ga{};
    ga.h = mix_ref.get(); ga.msg = dmsg.get(); ga.num_gates = 1; ga.m = m;
    set_gate_weights(ga, wd_m, wf_m, wg_m);
    ga.norm_w = dnw.get(); ga.out_bf16 = xm_ref.get(); ga.workspace = ws.view();
    dense::Router rt{};
    rt.x_bf16 = xm_ref.get(); rt.m = m; rt.w_bf16 = drw.get(); rt.bias = dbias.get();
    rt.idx = idx_ref.get(); rt.wts = wts_ref.get(); rt.workspace = ga.workspace;

    dense::mix(ma, ws.paths, ctx.stream.get());
    dense::gates(ga, ws.facts, ws.paths, ctx.stream.get());
    dense::router(rt, ws.facts, ws.paths, ctx.stream.get());
    ma.out_f32 = mix_got.get(); ga.h = mix_got.get(); ga.out_bf16 = xm_got.get();
    rt.x_bf16 = xm_got.get(); rt.idx = idx_got.get(); rt.wts = wts_got.get();
    dense::mix_gate_router(ma, ga, rt, ws.facts, ws.paths, ctx.stream.get());
    ctx.sync();
    const auto fn = weights::name_of(fmt);
    char what[96];
    std::snprintf(what, sizeof(what), "mix_gate_router M=%d nb=%d sms=%d %.*s", m, nb, ws.facts.sms,
                  static_cast<int>(fn.size()), fn.data());
    return OracleCheck{what, 1.0 / 64.0, 4e-3, 0.05}(bf16_download(xm_got), to_f64_vec(bf16_download(xm_ref))) &&
           check_router_parity(what, idx_ref, idx_got, wts_ref, wts_got, 1e-3, 1e-4);
}

bool test_mix_pair_gates_fused(const GpuContext& ctx, Rng& rng, int m, int nb, int q_cnt,
                               weights::DenseFormat fmt = weights::DenseFormat::bf16) {
    const std::size_t n = sz(m, k_h);
    const MixBlockTable tbl(rng, nb, n), mtbl(rng, 1, n);
    DeviceArray<float> dbase(randn(rng, n, 1.0)), dwrite(randn(rng, n, 0.7)), dmbase(randn(rng, n, 1.0)),
        dq(randn(rng, sz(q_cnt, k_h), 0.05)), dmq(randn(rng, sz(4, k_h), 0.05)),
        dnw(randn(rng, sz(3, k_h), 0.1, 1.0)),
        h_ref(sz(q_cnt) * n), h_got(sz(q_cnt) * n), msg_ref(4 * n), msg_got(4 * n);
    const DenseMat wd_m = make_dense(rng, 3 * 64, 2 * k_h, fmt, 0.02),
                   wf_m = make_dense(rng, 3 * k_h, 64, fmt, 0.1),
                   wg_m = make_dense(rng, 3 * k_h, 64, fmt, 0.1);
    DeviceArray<uint16_t> out_ref(3 * n), out_got(3 * n);
    DenseTestWs ws(ctx);

    dense::Mix ma{}, mb{};
    ma.blocks = tbl.ptr(); ma.nblocks = nb; ma.base = dbase.get(); ma.write = dwrite.get();
    ma.queries = dq.get(); ma.queries_count = q_cnt; ma.out_f32 = h_ref.get(); ma.m = m;
    mb.blocks = mtbl.ptr(); mb.nblocks = 1; mb.base = dmbase.get();
    mb.queries = dmq.get(); mb.queries_count = 4; mb.out_f32 = msg_ref.get(); mb.m = m;
    dense::Gates ga{};
    ga.h = h_ref.get(); ga.h_shared = (q_cnt == 1); ga.msg = msg_ref.get(); ga.num_gates = 3; ga.m = m;
    set_gate_weights(ga, wd_m, wf_m, wg_m);
    ga.norm_w = dnw.get(); ga.out_bf16 = out_ref.get(); ga.workspace = ws.view();

    dense::mix_pair(ma, mb, ws.paths, ctx.stream.get());
    dense::gates(ga, ws.facts, ws.paths, ctx.stream.get());
    ma.out_f32 = h_got.get(); mb.out_f32 = msg_got.get();
    ga.h = h_got.get(); ga.msg = msg_got.get(); ga.out_bf16 = out_got.get();
    dense::mix_pair_gates(ma, mb, ga, ws.facts, ws.paths, ctx.stream.get());
    ctx.sync();
    const auto fn = weights::name_of(fmt);
    char what[96];
    std::snprintf(what, sizeof(what), "mix_pair_gates M=%d nb=%d q=%d %.*s", m, nb, q_cnt,
                  static_cast<int>(fn.size()), fn.data());
    return OracleCheck{what, 1.0 / 64.0, 4e-3, 0.05}(bf16_download(out_got),
                                                     to_f64_vec(bf16_download(out_ref)));
}

bool test_q8_split_plane(const GpuContext& ctx, Rng& rng, int m, int rows, int k) {
    const DenseMat w = make_q8_split_dense(rng, rows, k, 0.04);
    const std::vector<float> x = randn_bf16(rng, sz(m, k), 1.0);
    DeviceArray<uint16_t> dx(to_bf16(x)), out_bf16(sz(m, rows));
    dense::gemv_bf16(dx.get(), m, k, w.desc(), out_bf16.get(), ctx.facts, ctx.paths, ctx.stream.get());
    ctx.sync();
    const auto got = bf16_download(out_bf16);
    const std::vector<double> ref = matvec_ref(w, x, m);
    char what[96];
    std::snprintf(what, sizeof(what), "q8_0 split-plane M=%d [%d,%d]", m, rows, k);
    bool ok = true;
    if (got.size() >= 8) {
        ok &= check_dp4a_parity(what, got, ref);
    } else {
        const auto raw_qs = w.data->download(), raw_ds = w.scales->download();
        const std::size_t n_blk = sz(rows, k / 32);
        std::vector<uint8_t> packed(n_blk * 34);
        for (std::size_t b = 0; b < n_blk; ++b) {
            std::memcpy(packed.data() + b * 34, raw_ds.data() + b * 2, 2);
            std::memcpy(packed.data() + b * 34 + 2, raw_qs.data() + b * 32, 32);
        }
        DeviceArray<uint8_t> d_raw(packed);
        DeviceArray<uint16_t> out_raw(sz(m, rows));
        weights::Dense w_raw{d_raw.get(), nullptr, nullptr, nullptr, rows, k, 0, weights::DenseFormat::q8_0};
        dense::gemv_bf16(dx.get(), m, k, w_raw, out_raw.get(), ctx.facts, ctx.paths, ctx.stream.get());
        ctx.sync();
        ok &= OracleCheck{what, 1.0 / 128.0, 1e-4, 1.0}(got, to_f64_vec(bf16_download(out_raw)));
    }
    if (m == 1 && rows <= 256) {
        DeviceArray<uint16_t> dq_out(sz(rows, k));
        dense::dequant_rows(w.desc(), dq_out.get(), ctx.stream.get());
        ctx.sync();
        std::vector<double> rnd(w.ref_vals.size());
        for (std::size_t i = 0; i < rnd.size(); ++i) rnd[i] = rbf(w.ref_vals[i]);
        ok &= OracleCheck{"q8_0 split dequant_rows", 1.0 / 128.0, 1e-5, 0.01}(
            bf16_download(dq_out), w.ref_vals, &rnd);
    }
    return ok;
}

bool test_gemv_bf16_prepared(const GpuContext& ctx, Rng& rng, int m, int k) {
    using F = weights::DenseFormat;
    const std::vector<float> x = randn_bf16(rng, sz(m, k), 1.0);
    DeviceArray<uint16_t> dx(to_bf16(x));
    dense::prepare_q8_1(dx.get(), m, k, true, ctx.stream.get());
    bool ok = true;
    auto check_mat = [&](const DenseMat& w, const char* tag) {
        DeviceArray<uint16_t> out(sz(m, w.rows));
        dense::gemv_bf16_prepared(dx.get(), m, k, w.desc(), out.get(), ctx.facts, ctx.paths,
                                  ctx.stream.get());
        ctx.sync();
        std::vector<double> rnd;
        const std::vector<double> ref = matvec_ref(w, x, m, &rnd);
        const auto got = bf16_download(out);
        ok &= (w.fmt == F::bf16) ? OracleCheck{tag, 1.0 / 64.0, 2e-5, 0.02}(got, ref, &rnd)
                                 : check_dp4a_parity(tag, got, ref);
    };
    check_mat(make_q8_split_dense(rng, 512, k, 0.04), "gemv_bf16_prepared q8_0_split");
    for (const auto& [rows, fmt, tag] : std::initializer_list<std::tuple<int, F, const char*>>{
             {256, F::q4_k, "gemv_bf16_prepared q4_k"},
             {512, F::q5_k, "gemv_bf16_prepared q5_k"},
             {640, F::q6_k, "gemv_bf16_prepared q6_k"},
             {256, F::iq4_xs, "gemv_bf16_prepared iq4_xs"},
             {64, F::bf16, "gemv_bf16_prepared bf16_fallback"}}) {
        check_mat(make_dense(rng, rows, k, fmt, 0.04), tag);
    }
    Rng q23_rng(20261230ULL ^ static_cast<uint64_t>(m * 4096 + k));
    check_mat(make_dense(q23_rng, 256, k, F::q2_k, 0.04), "gemv_bf16_prepared q2_k");
    check_mat(make_dense(q23_rng, 384, k, F::q3_k, 0.04), "gemv_bf16_prepared q3_k");
    return ok;
}

bool test_gemv_gated_mix(const GpuContext& ctx, Rng& rng, int m, int groups, int group_dim, int k,
                         weights::DenseFormat fmt, bool with_tap, bool emit_q8, bool x_q8_ready,
                         bool split_q8 = false) {
    const int rows = groups * group_dim;
    const DenseMat w = split_q8 ? make_q8_split_dense(rng, rows, k, 0.04) : make_dense(rng, rows, k, fmt, 0.04);
    const DenseMat w_next = make_dense(rng, 256, group_dim, weights::DenseFormat::q8_0, 0.04);
    const std::vector<float> x = randn_bf16(rng, sz(m, k), 1.0), xn = randn_bf16(rng, sz(m, rows), 0.5);
    DeviceArray<uint16_t> dx(to_bf16(x)), dxn(to_bf16(xn)), out(sz(m, group_dim));
    constexpr int num_taps = 4, tap_slot = 2;
    DeviceArray<uint16_t> dtaps(sz(m, num_taps, group_dim)), next_got(sz(m, w_next.rows));

    SEPPIA_TEST_CHECK(dense::can_gemv_gated_mix(w.desc(), m, groups, group_dim));
    if (x_q8_ready) dense::prepare_q8_1(dx.get(), m, k, dense::q8_1_needs_sum(fmt), ctx.stream.get(), 1);
    dense::GatedMixSpec spec{groups, group_dim, 1, 0, emit_q8,
                             with_tap ? dtaps.get() : nullptr,
                             with_tap ? sz(num_taps, group_dim) : 0,
                             with_tap ? sz(tap_slot, group_dim) : 0};
    dense::gemv_gated_mix(dx.get(), dxn.get(), m, k, w.desc(), spec, x_q8_ready, out.get(),
                          ctx.facts, ctx.paths, ctx.stream.get());
    if (emit_q8) {
        dense::gemv_bf16_prepared(out.get(), m, group_dim, w_next.desc(), next_got.get(), ctx.facts,
                                  ctx.paths, ctx.stream.get(), 0);
    }
    DeviceArray<uint16_t> gate_bf16(sz(m, rows));
    for (int off = 0; off < m; off += dense::k_max_decode_m) {
        const int cur = std::min(dense::k_max_decode_m, m - off);
        dense::gemv_bf16(dx.get() + sz(off, k), cur, k, w.desc(),
                         gate_bf16.get() + sz(off, rows), ctx.facts, ctx.paths, ctx.stream.get());
    }
    ctx.sync();
    const auto gate = bf16_download(gate_bf16), got = bf16_download(out);

    std::vector<float> ref_f(sz(m, group_dim));
    std::vector<double> ref_d(ref_f.size());
    for (int i = 0; i < m; ++i) {
        for (int d = 0; d < group_dim; ++d) {
            double acc = 0.0;
            for (int g = 0; g < groups; ++g) {
                const std::size_t off = sz(i * groups + g, group_dim) + sz(d);
                acc += static_cast<double>(xn[off]) * sigmoid_f64(gate[off]);
            }
            const double val = rbf(acc / groups);
            ref_f[sz(i, group_dim) + sz(d)] = static_cast<float>(val);
            ref_d[sz(i, group_dim) + sz(d)] = val;
        }
    }
    bool ok = check_dp4a_parity("gemv_gated_mix", got, ref_d);
    if (with_tap) {
        const auto taps = bf16_download(dtaps);
        std::vector<float> got_tap(got.size());
        for (int i = 0; i < m; ++i) {
            std::copy_n(&taps[sz(i * num_taps + tap_slot, group_dim)], group_dim, &got_tap[sz(i, group_dim)]);
        }
        ok &= check_dp4a_parity("gemv_gated_mix tap", got_tap, ref_d);
    }
    if (emit_q8) {
        DeviceArray<uint16_t> dref_out(to_bf16(ref_f)), next_ref(sz(m, w_next.rows));
        dense::gemv_bf16(dref_out.get(), m, group_dim, w_next.desc(), next_ref.get(), ctx.facts,
                         ctx.paths, ctx.stream.get());
        ctx.sync();
        ok &= check_dp4a_parity("gemv_gated_mix emit_q8", bf16_download(next_got),
                                to_f64_vec(bf16_download(next_ref)));
    }
    return ok;
}

bool test_gemv_silu_q8(const GpuContext& ctx, Rng& rng, int m, int silu_rows, int tail_rows, int k,
                       weights::DenseFormat fmt, bool split_q8, bool x_q8_ready) {
    const int rows = silu_rows + tail_rows;
    const DenseMat w = split_q8 ? make_q8_split_dense(rng, rows, k, 0.04) : make_dense(rng, rows, k, fmt, 0.04);
    const DenseMat w_up = make_dense(rng, 256, silu_rows, weights::DenseFormat::q6_k, 0.04);
    const std::vector<float> x = randn_bf16(rng, sz(m, k), 1.0);
    DeviceArray<uint16_t> dx(to_bf16(x)), lo_bf16(sz(m, silu_rows)), up_got(sz(m, w_up.rows));
    DeviceArray<float> tail(sz(m, std::max(1, tail_rows)));

    const bool is_native = dense::is_native_format(fmt);
    SEPPIA_TEST_CHECK(dense::can_gemv_silu_q8(w.desc(), m, silu_rows, tail_rows));
    if (x_q8_ready && !is_native) {
        dense::prepare_q8_1(dx.get(), m, k, dense::q8_1_needs_sum(fmt), ctx.stream.get(), 0);
    }
    const dense::SiluQ8Spec spec{silu_rows, tail_rows, 0.25f, 2.0f, 0, 1};
    dense::gemv_silu_q8(dx.get(), m, k, w.desc(), spec, x_q8_ready, lo_bf16.get(),
                        tail_rows > 0 ? tail.get() : nullptr, ctx.facts, ctx.paths, ctx.stream.get());
    if (!is_native) {
        dense::gemv_bf16_prepared(lo_bf16.get(), m, silu_rows, w_up.desc(), up_got.get(), ctx.facts,
                                  ctx.paths, ctx.stream.get(), 1);
    }
    std::vector<float> raw;
    if (fmt == weights::DenseFormat::fp8 || m > dense::k_max_decode_m) {
        ctx.sync();
        raw.resize(sz(m, rows));
        for (int i = 0; i < m; ++i) {
            for (int r = 0; r < rows; ++r) {
                raw[sz(i, rows) + sz(r)] = static_cast<float>(w.dot(r, &x[sz(i, k)]));
            }
        }
    } else {
        DeviceArray<uint16_t> raw_bf16(sz(m, rows));
        dense::gemv_bf16(dx.get(), m, k, w.desc(), raw_bf16.get(), ctx.facts, ctx.paths,
                         ctx.stream.get());
        ctx.sync();
        raw = bf16_download(raw_bf16);
    }
    const auto got_lo = bf16_download(lo_bf16), got_tail = tail.download(),
               got_up = bf16_download(up_got);

    std::vector<float> ref_lo(sz(m, silu_rows));
    std::vector<double> ref_lo_d(ref_lo.size()), ref_tail_d(sz(m, tail_rows));
    for (int i = 0; i < m; ++i) {
        for (int r = 0; r < silu_rows; ++r) {
            const double sv = rbf(silu_f64(raw[sz(i, rows) + sz(r)] * spec.pre_scale));
            ref_lo[sz(i, silu_rows) + sz(r)] = static_cast<float>(sv);
            ref_lo_d[sz(i, silu_rows) + sz(r)] = sv;
        }
        for (int t = 0; t < tail_rows; ++t) {
            ref_tail_d[sz(i, tail_rows) + sz(t)] =
                spec.tail_scale * sigmoid_f64(raw[sz(i, rows) + sz(silu_rows + t)] * spec.pre_scale);
        }
    }
    bool ok = check_dp4a_parity("gemv_silu_q8 lo", got_lo, ref_lo_d);
    if (tail_rows > 0) {
        ok &= check_dp4a_parity("gemv_silu_q8 tail",
                                std::vector<float>(got_tail.begin(), got_tail.begin() + sz(m, tail_rows)),
                                ref_tail_d);
    }
    if (!is_native) {
        DeviceArray<uint16_t> dref_lo(to_bf16(ref_lo)), up_ref(sz(m, w_up.rows));
        dense::gemv_bf16(dref_lo.get(), m, silu_rows, w_up.desc(), up_ref.get(), ctx.facts,
                         ctx.paths, ctx.stream.get());
        ctx.sync();
        ok &= check_dp4a_parity("gemv_silu_q8 chained q8_slot=1", got_up,
                                to_f64_vec(bf16_download(up_ref)));
    }
    return ok;
}

bool test_gemv_swiglu_bf16_prepared(const GpuContext& ctx, Rng& rng, int m, int rows, int k,
                                    weights::DenseFormat fmt, bool split_q8 = false) {
    const DenseMat wg = split_q8 ? make_q8_split_dense(rng, rows, k, 0.04) : make_dense(rng, rows, k, fmt, 0.04);
    const DenseMat wu = split_q8 ? make_q8_split_dense(rng, rows, k, 0.04) : make_dense(rng, rows, k, fmt, 0.04);
    const std::vector<float> x = randn_bf16(rng, sz(m, k), 1.0);
    DeviceArray<uint16_t> dx(to_bf16(x)), out(sz(m, rows));
    const bool is_native = dense::is_native_format(fmt);
    SEPPIA_TEST_CHECK(dense::supports_gemv_swiglu(wg.desc(), wu.desc(), m));
    if (!is_native) dense::prepare_q8_1(dx.get(), m, k, dense::q8_1_needs_sum(fmt), ctx.stream.get());
    dense::gemv_swiglu_bf16_prepared(dx.get(), m, k, wg.desc(), wu.desc(), out.get(), ctx.facts,
                                     ctx.paths, ctx.stream.get());
    DeviceArray<float> g_f32(sz(m, rows)), u_f32(sz(m, rows));
    for (int off = 0; off < m; off += dense::k_max_decode_m) {
        const int cur = std::min(dense::k_max_decode_m, m - off);
        dense::gemv(dx.get() + sz(off, k), cur, k, wg.desc(), g_f32.get() + sz(off, rows),
                    ctx.facts, ctx.paths, ctx.stream.get());
        dense::gemv(dx.get() + sz(off, k), cur, k, wu.desc(), u_f32.get() + sz(off, rows),
                    ctx.facts, ctx.paths, ctx.stream.get());
    }
    ctx.sync();

    const auto got = bf16_download(out), gv = g_f32.download(), uv = u_f32.download();
    std::vector<double> sep_ref(got.size()), f64_ref(got.size());
    for (int i = 0; i < m; ++i) {
        for (int r = 0; r < rows; ++r) {
            const std::size_t idx = sz(i, rows) + sz(r);
            sep_ref[idx] = silu_f64(gv[idx]) * uv[idx];
            f64_ref[idx] = silu_f64(wg.dot(r, &x[sz(i, k)])) * wu.dot(r, &x[sz(i, k)]);
        }
    }
    const double sep_l2 = rel_l2(got, sep_ref), f64_l2 = rel_l2(got, f64_ref);
    bool ok = (sep_l2 < 1.0e-2 && f64_l2 < 2.0e-2);
    const auto fn = weights::name_of(fmt);
    std::printf("%s gemv_swiglu_bf16_prepared M=%d [%d,%d] %.*s%s: sep_rel_l2=%.5f f64_rel_l2=%.5f\n",
                ok ? "PASS" : "FAIL", m, rows, k, static_cast<int>(fn.size()), fn.data(),
                split_q8 ? "_split" : "", sep_l2, f64_l2);
    if (dense::can_gemv_swiglu_q8(wg.desc(), wu.desc(), m)) {
        dense::prepare_q8_1(dx.get(), m, k, dense::q8_1_needs_sum(fmt), ctx.stream.get(), 0);
        const DenseMat wd = make_dense(rng, 256, rows, weights::DenseFormat::q8_0, 0.04);
        DeviceArray<uint16_t> q8_out(sz(m, rows)), dn_got(sz(m, wd.rows)), dn_ref(sz(m, wd.rows));
        SEPPIA_TEST_CHECK(dense::gemv_swiglu_bf16_prepared(dx.get(), m, k, wg.desc(), wu.desc(),
                                                           q8_out.get(), ctx.facts, ctx.paths,
                                                           ctx.stream.get(), 0, 1));
        if (m <= dense::k_max_decode_m) {
            dense::gemv_bf16_prepared(q8_out.get(), m, rows, wd.desc(), dn_got.get(), ctx.facts,
                                      ctx.paths, ctx.stream.get(), 1);
            dense::gemv_bf16(out.get(), m, rows, wd.desc(), dn_ref.get(), ctx.facts, ctx.paths,
                             ctx.stream.get());
            ctx.sync();
            ok &= check_dp4a_parity("gemv_swiglu_q8 out_bf16", bf16_download(q8_out), to_f64_vec(got));
            ok &= check_dp4a_parity("gemv_swiglu_q8 chained down", bf16_download(dn_got),
                                    to_f64_vec(bf16_download(dn_ref)));
        } else {
            dense::prepare_q8_1(q8_out.get(), m, rows, true, ctx.stream.get(), 2);
            ctx.sync();
            const auto q1 = dense::q8_1_scratch(1);
            const auto q2 = dense::q8_1_scratch(2);
            const std::size_t q_blks = sz(m, rows / 32);
            ok &= check_dp4a_parity("gemv_swiglu_q8 out_bf16", bf16_download(q8_out), to_f64_vec(got));
            ok &= (download_vec<int32_t>(q1.qs, q_blks * 8u) ==
                   download_vec<int32_t>(q2.qs, q_blks * 8u));
            ok &= (download_vec<float>(reinterpret_cast<const float*>(q1.ds), q_blks * 2u) ==
                   download_vec<float>(reinterpret_cast<const float*>(q2.ds), q_blks * 2u));
        }
    }
    return ok;
}

struct BenchPool {
    std::size_t data_bytes = 0, scale_bytes = 0, slot_bytes = 0;
    int slots = 0;
    DeviceArray<uint8_t> buf;

    BenchPool(std::size_t data, std::size_t scales, std::size_t min_pool = (192ull << 20))
        : data_bytes(data), scale_bytes(scales),
          slot_bytes(((data + scales) + 4095) & ~std::size_t(4095)),
          slots(static_cast<int>(std::max<std::size_t>(2, min_pool / slot_bytes + 1))),
          buf(slot_bytes * sz(slots)) {
        CUDA_CHECK(cudaMemset(buf.get(), 0x11, buf.bytes()));
        cuda::sync_setup(nullptr);
    }

    weights::Dense desc(int slot, int rows, int cols, weights::DenseFormat fmt,
                        weights::DenseLayout layout = weights::DenseLayout::row_major) {
        weights::Dense d{};
        uint8_t* base = buf.get() + sz(slot % slots) * slot_bytes;
        d.data = base;
        d.scales = scale_bytes > 0 ? base + ((data_bytes + 255) & ~std::size_t(255)) : nullptr;
        d.rows = rows;
        d.cols = cols;
        d.format = fmt;
        d.layout = layout;
        return d;
    }
};

void run_dense_bench(const GpuContext& ctx, bool s8tc) {
    using F = weights::DenseFormat;
    using L = weights::DenseLayout;
    const L lay = s8tc ? L::s8tc_16x32 : L::row_major;
    const Stream s = ctx.stream.get();
    std::printf("GPU facts: sms=%d sm=%d.%d l2=%zu MiB\n", ctx.facts.sms, ctx.facts.cc_major,
                ctx.facts.cc_minor, ctx.facts.l2_bytes >> 20);
    DeviceArray<uint16_t> x(sz(32, 16384)), xn(sz(32, 8192)), out(sz(32, s8tc ? 32768 : 262144));
    CUDA_CHECK(cudaMemset(x.get(), 0x3c, x.bytes()));
    CUDA_CHECK(cudaMemset(xn.get(), 0x3c, xn.bytes()));
    DeviceArray<float> tail(256);
    const std::size_t cold = s8tc ? std::max<std::size_t>(192ull << 20, 3 * ctx.facts.l2_bytes)
                                  : std::max<std::size_t>(64ull << 20, 2 * ctx.facts.l2_bytes);
    auto weight_bytes = [&](F fmt, int rows, int cols, std::size_t& db, std::size_t& sb) {
        if (s8tc) { db = dense::s8tc_matrix_bytes(fmt, rows, cols); sb = 0; return; }
        const std::size_t n = sz(rows, cols);
        db = fmt == F::q3_k ? (n / 256 * 110)
                            : (fmt == F::q5_k ? (n / 256 * 176) : (fmt == F::q6_k ? (n / 256 * 210) : n));
        sb = fmt == F::q8_0 ? (sz(rows, cols / 32) * 2) : 0;
    };
    auto report = [&](const char* tag, int m, std::size_t bytes, double us) {
        std::printf("%-30s M=%2d | %7.2f us | %7.1f GB/s\n", tag, m, us,
                    static_cast<double>(bytes) / (us * 1e3));
    };
    struct GemvRow { const char* tag; F fmt; int rows, cols; };
    const std::vector<GemvRow> gemv_rows =
        s8tc ? std::vector<GemvRow>{{"s8tc gemv q8_0 [64,2048]", F::q8_0, 64, 2048},
                                    {"s8tc gemv q8_0 [2048,512]", F::q8_0, 2048, 512},
                                    {"s8tc gemv q8_0 [2048,4096]", F::q8_0, 2048, 4096},
                                    {"s8tc gemv q8_0 [9216,2048]", F::q8_0, 9216, 2048},
                                    {"s8tc gemv q8_0 [12288,2048]", F::q8_0, 12288, 2048},
                                    {"s8tc gemv q5_k [12288,2048]", F::q5_k, 12288, 2048},
                                    {"s8tc gemv q3_k [2048,2048]", F::q3_k, 2048, 2048},
                                    {"s8tc gemv q3_k [12288,2048]", F::q3_k, 12288, 2048}}
             : std::vector<GemvRow>{{"q8_0 [2048,4096]", F::q8_0, 2048, 4096},
                                    {"q8_0 [2048,512]", F::q8_0, 2048, 512},
                                    {"q8_0 [9216,2048]", F::q8_0, 9216, 2048},
                                    {"q5_k [12288,2048]", F::q5_k, 12288, 2048},
                                    {"q3_k [2048,2048]", F::q3_k, 2048, 2048},
                                    {"q3_k [12288,2048]", F::q3_k, 12288, 2048},
                                    {"q6_k [248320,2048]", F::q6_k, 248320, 2048}};

    const std::vector<int> ms =
        s8tc ? std::vector<int>{1, 8, 16, 20, 24, 32} : std::vector<int>{8, 1};
    for (int m : ms) {
        for (const auto& r : gemv_rows) {
            std::size_t db = 0, sb = 0;
            weight_bytes(r.fmt, r.rows, r.cols, db, sb);
            BenchPool pool(db, sb, cold);
            dense::prepare_q8_1(x.get(), m, r.cols, dense::q8_1_needs_sum(r.fmt), s, 0);
            const double us = graph_avg_us(s, pool.slots * 4, [&](int it) {
                dense::gemv_bf16_prepared(x.get(), m, r.cols, pool.desc(it, r.rows, r.cols, r.fmt, lay),
                                          out.get(), ctx.facts, ctx.paths, s, 0);
            });
            report(r.tag, m, db + sb, us);
        }
        {
            std::size_t db = 0, sb = 0;
            weight_bytes(F::q8_0, 260, 8192, db, sb);
            BenchPool pool(db, sb, cold);
            const dense::SiluQ8Spec spec{256, 4, 0.25f, 2.0f, 0, 1};
            const weights::Dense w0 = pool.desc(0, 260, 8192, F::q8_0, lay);
            if (dense::can_gemv_silu_q8(w0, m, 256, 4)) {
                dense::prepare_q8_1(x.get(), m, 8192, false, s, 0);
                const double us = graph_avg_us(s, pool.slots * 4, [&](int it) {
                    dense::gemv_silu_q8(x.get(), m, 8192, pool.desc(it, 260, 8192, F::q8_0, lay), spec,
                                        true, out.get(), tail.get(), ctx.facts, ctx.paths, s);
                });
                report(s8tc ? "s8tc silu q8_0 [260,8192]" : "silu_q8 [260,8192]", m, db + sb, us);
            }
        }
        for (F fmt : {F::q6_k, F::q8_0}) {
            std::size_t db = 0, sb = 0;
            weight_bytes(fmt, 8192, 256, db, sb);
            BenchPool pool(db, sb, cold);
            const dense::GatedMixSpec spec{4, 2048, 1, 0, true, nullptr, 0, 0};
            dense::prepare_q8_1(x.get(), m, 256, false, s, 1);
            const double us = graph_avg_us(s, pool.slots * 4, [&](int it) {
                dense::gemv_gated_mix(x.get(), xn.get(), m, 256, pool.desc(it, 8192, 256, fmt, lay),
                                      spec, true, out.get(), ctx.facts, ctx.paths, s);
            });
            char lbl[48];
            const auto fn = weights::name_of(fmt);
            std::snprintf(lbl, sizeof(lbl), "%sgated_mix %.*s [8192,256]", s8tc ? "s8tc " : "",
                          static_cast<int>(fn.size()), fn.data());
            report(lbl, m, db + sb, us);
        }
        {
            std::size_t db = 0, sb = 0;
            weight_bytes(F::q8_0, 512, 2048, db, sb);
            BenchPool pg(db, sb, cold), pu(db, sb, cold);
            dense::prepare_q8_1(x.get(), m, 2048, false, s, 0);
            const double us = graph_avg_us(s, pg.slots * 4, [&](int it) {
                (void)dense::gemv_swiglu_bf16_prepared(
                    x.get(), m, 2048, pg.desc(it, 512, 2048, F::q8_0, lay),
                    pu.desc(it, 512, 2048, F::q8_0, lay), out.get(), ctx.facts, ctx.paths, s, 0, 1);
            });
            report(s8tc ? "s8tc swiglu q8_0 2x[512,2048]" : "swiglu q8_0 2x[512,2048]", m,
                   2 * (db + sb), us);
        }
        if (s8tc) {
            struct RtCase { const char* tag; int rows, hidden, experts; bool softmax, extra, non_coop; };
            for (const RtCase& rc : {RtCase{"router_256+extra [257,2048]", 257, 2048, 256, true, true, false},
                                     {"router_fast [128,2304]", 128, 2304, 128, false, false, true}}) {
                const std::size_t wb = sz(rc.rows, rc.hidden) * sizeof(uint16_t);
                BenchPool pool(wb, 0, cold);
                DenseTestWs rws(ctx, 0, rc.non_coop, m, rc.experts);
                DeviceArray<float> bias(rc.experts), wts(sz(m, 8));
                DeviceArray<int32_t> idx(sz(m, 8));
                DeviceArray<uint16_t> ex_out(sz(m));
                const double us = graph_avg_us(s, pool.slots * 4, [&](int it) {
                    const uint8_t* wp = pool.buf.get() + sz(it % pool.slots) * pool.slot_bytes;
                    dense::Router ra{};
                    ra.x_bf16 = x.get(); ra.m = m; ra.w_bf16 = wp;
                    ra.bias = rc.softmax ? nullptr : bias.get();
                    ra.idx = idx.get(); ra.wts = wts.get();
                    ra.hidden = rc.hidden; ra.experts = rc.experts; ra.top_k = 8;
                    ra.score = rc.softmax ? RouterScore::softmax : RouterScore::sigmoid; ra.workspace = rws.view();
                    if (rc.extra) {
                        ra.extra_row_w_bf16 = wp + sz(rc.experts, rc.hidden) * sizeof(uint16_t);
                        ra.extra_row_out_bf16 = ex_out.get();
                    }
                    dense::router(ra, rws.facts, rws.paths, s);
                });
                report(rc.tag, m, wb, us);
            }
        }
    }
}

bool test_s8tc_16x32(const GpuContext& ctx, Rng& rng) {
    using F = weights::DenseFormat;
    const Stream s = ctx.stream.get();
    auto sms_facts = [&](int sms) { gpu::Facts f = ctx.facts; f.sms = sms; return f; };
    auto swiglu_ref_vec = [](const DenseMat& wg, const DenseMat& wu, const std::vector<float>& x, int m) {
        std::vector<double> ref(sz(m, wg.rows));
        for (int mi = 0; mi < m; ++mi) {
            for (int r = 0; r < wg.rows; ++r) {
                ref[sz(mi, wg.rows) + sz(r)] = silu_f64(wg.dot(r, &x[sz(mi, wg.cols)])) * wu.dot(r, &x[sz(mi, wg.cols)]);
            }
        }
        return ref;
    };
    bool ok = true;

    for (F fmt : {F::q4_0, F::q5_0, F::q8_0, F::q3_k, F::q4_k, F::q5_k, F::q6_k, F::iq4_nl, F::iq4_xs}) {
        const int rows = (fmt == F::q8_0) ? 260 : 512, cols = 512;
        const DenseMat raw = make_dense(rng, rows, cols, fmt, 0.04);
        DeviceArray<uint8_t> tiles;
        const weights::Dense w_s8 = repack_s8tc(ctx, raw, tiles);
        DeviceArray<uint16_t> dq_raw(sz(rows, cols)), dq_s8(sz(rows, cols));
        dense::dequant_rows(raw.desc(), dq_raw.get(), s);
        dense::dequant_rows(w_s8, dq_s8.get(), s);
        ctx.sync();
        const auto fn = weights::name_of(fmt);
        char tag[96];
        std::snprintf(tag, sizeof(tag), "s8tc dequant_rows %.*s", static_cast<int>(fn.size()), fn.data());
        ok &= check_dp4a_parity(tag, bf16_download(dq_s8), to_f64_vec(bf16_download(dq_raw)));

        for (int m : {1, 8, 32}) {
            const std::vector<float> x = randn_bf16(rng, sz(m, cols), 0.5);
            DeviceArray<uint16_t> dx(to_bf16(x)), y_s8(sz(m, rows));
            if (m <= 8) {
                dense::prepare_q8_1(dx.get(), m, cols, dense::q8_1_needs_sum(fmt), s, 0);
                dense::gemv_bf16_prepared(dx.get(), m, cols, w_s8, y_s8.get(), ctx.facts, ctx.paths, s, 0);
            } else {
                const std::size_t ws_b = dense::small_gemm_q8_scratch_bytes(m, cols);
                DeviceArray<uint8_t> ws(ws_b);
                dense::small_gemm_bf16(dx.get(), m, cols, w_s8, y_s8.get(), ws.get(), ws_b, false, ctx.facts, ctx.paths, s);
            }
            ctx.sync();
            std::snprintf(tag, sizeof(tag), "s8tc gemv/small M=%d %.*s", m, static_cast<int>(fn.size()), fn.data());
            ok &= check_dp4a_parity(tag, bf16_download(y_s8), matvec_ref(raw, x, m));
        }
    }

    {
        const DenseMat raw_q3 = make_dense(rng, 2048, 2048, F::q3_k, 0.03);
        DeviceArray<uint8_t> tiles;
        const weights::Dense w_s8 = repack_s8tc(ctx, raw_q3, tiles);
        for (int m : {1, 4, 8}) {
            const std::vector<float> x = randn_bf16(rng, sz(m, 2048), 0.5);
            DeviceArray<uint16_t> dx(to_bf16(x)), y_s8(sz(m, 2048));
            dense::prepare_q8_1(dx.get(), m, 2048, false, s, 0);
            dense::gemv_bf16_prepared(dx.get(), m, 2048, w_s8, y_s8.get(), ctx.facts, ctx.paths, s, 0);
            ctx.sync();
            char tag[96];
            std::snprintf(tag, sizeof(tag), "s8tc prod q3_k [2048,2048] M=%d", m);
            ok &= check_dp4a_parity(tag, bf16_download(y_s8), matvec_ref(raw_q3, x, m));
        }
    }

    {
        constexpr int rows = 260, silu_rows = 256, tail_rows = 4, cols = 8192;
        const DenseMat raw_dn = make_dense(rng, rows, cols, F::q8_0, 0.02),
                       raw_up = make_dense(rng, 8192, 256, F::q6_k, 0.04);
        DeviceArray<uint8_t> t_dn, t_up;
        const weights::Dense w_dn = repack_s8tc(ctx, raw_dn, t_dn), w_up = repack_s8tc(ctx, raw_up, t_up);

        for (int m : {1, 2, 4, 8}) {
            const std::vector<float> xn = randn_bf16(rng, sz(m, cols), 0.5);
            DeviceArray<uint16_t> dxn(to_bf16(xn)), silu_raw(sz(m, silu_rows)), silu_s8(sz(m, silu_rows)),
                mix_raw(sz(m, 2048)), mix_s8(sz(m, 2048)), tap_s8(sz(m, 2048));
            DeviceArray<float> tail_raw(sz(m, tail_rows)), tail_s8(sz(m, tail_rows));
            const dense::SiluQ8Spec sspec{silu_rows, tail_rows, 0.25f, 2.0f, 0, 1};
            const dense::GatedMixSpec mspec{4, 2048, 1, 0, true, tap_s8.get(), 2048, 0};

            dense::gemv_silu_q8(dxn.get(), m, cols, raw_dn.desc(), sspec, false, silu_raw.get(), tail_raw.get(), ctx.facts, ctx.paths, s);
            dense::gemv_gated_mix(silu_raw.get(), dxn.get(), m, 256, raw_up.desc(), mspec, true, mix_raw.get(), ctx.facts, ctx.paths, s);
            ctx.sync();
            const auto sr_d = to_f64_vec(bf16_download(silu_raw)), tr_d = to_f64_vec(tail_raw.download()),
                       mr_d = to_f64_vec(bf16_download(mix_raw));
            auto run_pair = [&](const gpu::Facts& f) {
                dense::gemv_silu_q8(dxn.get(), m, cols, w_dn, sspec, false, silu_s8.get(), tail_s8.get(), f, ctx.paths, s);
                dense::gemv_gated_mix(silu_s8.get(), dxn.get(), m, 256, w_up, mspec, true, mix_s8.get(), f, ctx.paths, s);
            };
            for (int test_sms : {82, 128, 188}) {
                const auto f_sms = sms_facts(test_sms);
                for (int rep = 0; rep < 2; ++rep) {
                    silu_s8.poison_nan(s); tail_s8.poison_nan(s); mix_s8.poison_nan(s); tap_s8.poison_nan(s);
                    run_pair(f_sms);
                    ctx.sync();
                    ok &= check_dp4a_parity("s8tc silu_q8 sms", bf16_download(silu_s8), sr_d);
                    ok &= check_dp4a_parity("s8tc silu_q8 tail sms", tail_s8.download(), tr_d);
                    ok &= check_dp4a_parity("s8tc gated_mix split_s", bf16_download(mix_s8), mr_d);
                    SEPPIA_TEST_CHECK(mix_s8.download() == tap_s8.download());
                }
            }
            const auto f188 = sms_facts(188);
            verify_graph_capture_parity(s, [&] { run_pair(f188); }, mix_s8,
                                        [&] { silu_s8.poison_nan(s); tail_s8.poison_nan(s); tap_s8.poison_nan(s); });
        }

        {
            const DenseMat raw_g = make_dense(rng, 512, 2048, F::q8_0, 0.03),
                           raw_u = make_dense(rng, 512, 2048, F::q8_0, 0.03),
                           raw_o = make_dense(rng, 2048, 512, F::q8_0, 0.03);
            DeviceArray<uint8_t> tg, tu, to;
            const weights::Dense wg = repack_s8tc(ctx, raw_g, tg), wu = repack_s8tc(ctx, raw_u, tu),
                                 wo = repack_s8tc(ctx, raw_o, to);
            for (int m : {1, 2, 4, 8}) {
                const std::vector<float> x = randn_bf16(rng, sz(m, 2048), 0.5);
                DeviceArray<uint16_t> dx(to_bf16(x)), sw_out(sz(m, 512)), dn_out(sz(m, 2048));
                const auto sw_ref = swiglu_ref_vec(raw_g, raw_u, x, m);
                auto run_sw = [&](const gpu::Facts& f) {
                    dense::prepare_q8_1(dx.get(), m, 2048, false, s, 0);
                    SEPPIA_TEST_CHECK(dense::gemv_swiglu_bf16_prepared(dx.get(), m, 2048, wg, wu, sw_out.get(), f, ctx.paths, s, 0, 1));
                    dense::gemv_bf16_prepared(sw_out.get(), m, 512, wo, dn_out.get(), f, ctx.paths, s, 1);
                };
                for (int test_sms : {82, 128, 188}) {
                    const auto f_sms = sms_facts(test_sms);
                    for (int rep = 0; rep < 2; ++rep) {
                        sw_out.poison_nan(s); dn_out.poison_nan(s);
                        run_sw(f_sms);
                        ctx.sync();
                        char tag[64];
                        std::snprintf(tag, sizeof(tag), "s8tc swiglu M=%d sms=%d rep=%d", m, test_sms, rep);
                        ok &= check_rel_l2(tag, bf16_download(sw_out), sw_ref, 2.0e-2);
                        for (uint16_t bits : dn_out.download()) SEPPIA_TEST_CHECK(std::isfinite(bf16_to_f32(bits)));
                    }
                }
                const auto f188 = sms_facts(188);
                verify_graph_capture_parity(s, [&] { run_sw(f188); }, dn_out, [&] { sw_out.poison_nan(s); });
            }
        }

        {
            constexpr int m = 32;
            const std::vector<float> xn = randn_bf16(rng, sz(m, cols), 0.5);
            DeviceArray<uint16_t> dxn(to_bf16(xn)), mix_s8(sz(m, 2048));
            DeviceArray<float> tail_s8(sz(m, tail_rows));
            const dense::SiluQ8Spec dspec{silu_rows, tail_rows, 0.25f, 2.0f, 0, 1};
            const dense::GatedMixSpec uspec{4, 2048, 1, 0, true, nullptr, 0, 0};
            SEPPIA_TEST_CHECK(dense::can_gemv_silu_q8(w_dn, m, silu_rows, tail_rows));
            SEPPIA_TEST_CHECK(dense::can_gemv_gated_mix(w_up, m, 4, 2048));
            dense::gemv_silu_q8(dxn.get(), m, cols, w_dn, dspec, false, nullptr, tail_s8.get(),
                                ctx.facts, ctx.paths, s);
            dense::gemv_gated_mix(nullptr, dxn.get(), m, silu_rows, w_up, uspec, true, mix_s8.get(),
                                  ctx.facts, ctx.paths, s);
            ctx.sync();
            std::vector<double> ref_t(sz(m, tail_rows)), ref_m(sz(m, 2048));
            for (int mi = 0; mi < m; ++mi) {
                std::vector<float> silu(silu_rows);
                for (int r = 0; r < silu_rows; ++r) silu[sz(r)] = static_cast<float>(silu_f64(raw_dn.dot(r, &xn[sz(mi, cols)]) * 0.25));
                for (int r = 0; r < tail_rows; ++r) ref_t[sz(mi, tail_rows) + sz(r)] = 2.0 * sigmoid_f64(raw_dn.dot(silu_rows + r, &xn[sz(mi, cols)]) * 0.25);
                for (int d = 0; d < 2048; ++d) {
                    double acc = 0.0;
                    for (int g = 0; g < 4; ++g) acc += sigmoid_f64(raw_up.dot(g * 2048 + d, silu.data())) * xn[sz(mi, cols) + sz(g * 2048 + d)];
                    ref_m[sz(mi, 2048) + sz(d)] = acc * 0.25;
                }
            }
            ok &= check_dp4a_parity("s8tc fused hc_mix M=32 tail", tail_s8.download(), ref_t);
            ok &= check_rel_l2("s8tc fused hc_mix M=32 out", bf16_download(mix_s8), ref_m, 2.0e-2);

            dense::prepare_q8_1(mix_s8.get(), m, 2048, true, s, 1);
            ctx.sync();
            const auto q0 = dense::q8_1_scratch(0);
            const auto q1 = dense::q8_1_scratch(1);
            const std::size_t q_blks = sz(m, 2048 / 32);
            const auto qs0 = download_vec<int32_t>(q0.qs, q_blks * 8u);
            const auto qs1 = download_vec<int32_t>(q1.qs, q_blks * 8u);
            const auto ds0 = download_vec<float>(reinterpret_cast<const float*>(q0.ds), q_blks * 2u);
            const auto ds1 = download_vec<float>(reinterpret_cast<const float*>(q1.ds), q_blks * 2u);
            const bool chain_exact = (qs0 == qs1) && (ds0 == ds1);
            std::printf("%s s8tc fused hc_mix q8_chain M=32 bit-exact=%d\n",
                        chain_exact ? "PASS" : "FAIL", int(chain_exact));
            ok &= chain_exact;
        }

        {
            constexpr int m = 48;
            const std::vector<float> xn = randn_bf16(rng, sz(m, cols), 0.5);
            DeviceArray<uint16_t> dxn(to_bf16(xn)), mix_s8(sz(m, 2048));
            DeviceArray<float> tail_s8(sz(m, tail_rows));
            SEPPIA_TEST_CHECK(dense::supports_small_gemm_gated_mix(w_dn, w_up, m, silu_rows,
                                                                   tail_rows, 4, 2048));
            const std::size_t ws_b =
                dense::small_gemm_gated_mix_scratch_bytes(m, cols, rows, silu_rows);
            DeviceArray<uint8_t> ws(ws_b);
            dense::small_gemm_gated_mix(dxn.get(), m, cols, w_dn, w_up, silu_rows, tail_rows, 4,
                                        2048, 0.25f, 2.0f, tail_s8.get(), mix_s8.get(), nullptr, 0,
                                        0, ws.get(), ws_b, ctx.facts, ctx.paths, s);
            ctx.sync();
            std::vector<double> ref_t(sz(m, tail_rows)), ref_m(sz(m, 2048));
            for (int mi = 0; mi < m; ++mi) {
                std::vector<float> silu(silu_rows);
                for (int r = 0; r < silu_rows; ++r) silu[sz(r)] = static_cast<float>(silu_f64(raw_dn.dot(r, &xn[sz(mi, cols)]) * 0.25));
                for (int r = 0; r < tail_rows; ++r) ref_t[sz(mi, tail_rows) + sz(r)] = 2.0 * sigmoid_f64(raw_dn.dot(silu_rows + r, &xn[sz(mi, cols)]) * 0.25);
                for (int d = 0; d < 2048; ++d) {
                    double acc = 0.0;
                    for (int g = 0; g < 4; ++g) acc += sigmoid_f64(raw_up.dot(g * 2048 + d, silu.data())) * xn[sz(mi, cols) + sz(g * 2048 + d)];
                    ref_m[sz(mi, 2048) + sz(d)] = acc * 0.25;
                }
            }
            ok &= check_dp4a_parity("s8tc small_gemm_gated_mix M=48 tail", tail_s8.download(), ref_t);
            ok &= check_rel_l2("s8tc small_gemm_gated_mix M=48 out", bf16_download(mix_s8), ref_m, 2.0e-2);
        }

        for (int m : {16, 24, 32}) {
            const DenseMat rg = make_dense(rng, 256, 2048, F::q4_k, 0.03);
            const DenseMat ru = make_dense(rng, 256, 2048, F::q4_k, 0.03);
            DeviceArray<uint8_t> tg, tu;
            const weights::Dense wg = repack_s8tc(ctx, rg, tg);
            const weights::Dense wu = repack_s8tc(ctx, ru, tu);
            const std::vector<float> x = randn_bf16(rng, sz(m, 2048), 0.5);
            DeviceArray<uint16_t> dx(to_bf16(x)), sw_out(sz(m, 256));
            dense::prepare_q8_1(dx.get(), m, 2048, true, s, 0);
            const bool emitted = dense::gemv_swiglu_bf16_prepared(
                dx.get(), m, 2048, wg, wu, sw_out.get(), ctx.facts, ctx.paths, s, 0, 1);
            dense::prepare_q8_1(sw_out.get(), m, 256, true, s, 2);
            ctx.sync();
            const auto q1 = dense::q8_1_scratch(1);
            const auto q2 = dense::q8_1_scratch(2);
            const std::size_t q_blks = sz(m, 256 / 32);
            const bool q8_eq =
                emitted &&
                (download_vec<int32_t>(q1.qs, q_blks * 8u) ==
                 download_vec<int32_t>(q2.qs, q_blks * 8u)) &&
                (download_vec<float>(reinterpret_cast<const float*>(q1.ds), q_blks * 2u) ==
                 download_vec<float>(reinterpret_cast<const float*>(q2.ds), q_blks * 2u));
            const auto g_ref = matvec_ref(rg, x, m), u_ref = matvec_ref(ru, x, m);
            std::vector<double> sw_ref(g_ref.size());
            for (std::size_t i = 0; i < sw_ref.size(); ++i) {
                sw_ref[i] = silu_f64(g_ref[i]) * u_ref[i];
            }
            char tag[64];
            std::snprintf(tag, sizeof(tag), "s8tc swiglu wide M=%d", m);
            ok &= check_rel_l2(tag, bf16_download(sw_out), sw_ref, 2.0e-2) && q8_eq;
        }
    }

    struct WaveCase { const char* name; int rows, cols; double sd; int graph_sms; };
    for (const WaveCase& wc : {WaveCase{"s8tc gdn.ba [64,2048]", 64, 2048, 0.04, 0},
                               {"s8tc ssm_out [2048,4096]", 2048, 4096, 0.02, 82},
                               {"s8tc attn_wo [2304,3072]", 2304, 3072, 0.02, 128},
                               {"s8tc q8 tail [2035,512]", 2035, 512, 0.04, 0}}) {
        const DenseMat raw = make_dense(rng, wc.rows, wc.cols, F::q8_0, wc.sd);
        DeviceArray<uint8_t> tiles;
        const weights::Dense w = repack_s8tc(ctx, raw, tiles);
        for (int m : {1, 8}) {
            const std::vector<float> x = randn_bf16(rng, sz(m, wc.cols), 0.5);
            DeviceArray<uint16_t> dx(to_bf16(x)), y_s8(sz(m, wc.rows));
            const std::vector<double> ref = matvec_ref(raw, x, m);
            auto run_g = [&](const gpu::Facts& f) {
                dense::prepare_q8_1(dx.get(), m, wc.cols, false, s, 0);
                dense::gemv_bf16_prepared(dx.get(), m, wc.cols, w, y_s8.get(), f, ctx.paths, s, 0);
            };
            for (int test_sms : {82, 128, 170}) {
                const auto f_sms = sms_facts(test_sms);
                y_s8.poison_nan(s);
                run_g(f_sms);
                ctx.sync();
                ok &= check_dp4a_parity(wc.name, bf16_download(y_s8), ref);
                if (m == 1) {
                    DeviceArray<float> y_f32(sz(wc.rows));
                    y_f32.poison_nan(s);
                    dense::gemv(dx.get(), 1, wc.cols, w, y_f32.get(), f_sms, ctx.paths, s);
                    ctx.sync();
                    ok &= check_dp4a_parity(wc.name, y_f32.download(), ref);
                }
            }
            if (m == 8 && wc.graph_sms > 0) {
                const auto fw = sms_facts(wc.graph_sms);
                verify_graph_capture_parity(s, [&] { run_g(fw); }, y_s8, [&] { y_s8.poison_nan(s); });
            }
        }
    }

    {
        constexpr int rows = 512, cols = 2048;
        const DenseMat raw_g = make_dense(rng, rows, cols, F::q8_0, 0.04),
                       raw_u = make_dense(rng, rows, cols, F::q8_0, 0.04);
        DeviceArray<uint8_t> tg, tu;
        const weights::Dense wg = repack_s8tc(ctx, raw_g, tg), wu = repack_s8tc(ctx, raw_u, tu);
        for (int m : {1, 8}) {
            const std::vector<float> x = randn_bf16(rng, sz(m, cols), 0.5);
            DeviceArray<uint16_t> dx(to_bf16(x)), y_s8(sz(m, rows));
            dense::prepare_q8_1(dx.get(), m, cols, false, s, 0);
            SEPPIA_TEST_CHECK(dense::gemv_swiglu_bf16_prepared(dx.get(), m, cols, wg, wu, y_s8.get(), ctx.facts, ctx.paths, s, 0, 1));
            ctx.sync();
            ok &= check_rel_l2("s8tc swiglu_q8", bf16_download(y_s8), swiglu_ref_vec(raw_g, raw_u, x, m), 2.0e-2);
        }
    }
    return ok;
}

bool test_pack_bf16_to_q8_0(GpuContext& ctx, Rng& rng) {
    bool ok = true;
    dense::pack_bf16_to_q8_0(nullptr, 0, 32, nullptr, ctx.stream.get());
    for (const auto& [rows, cols] : std::initializer_list<std::pair<int, int>>{{1, 32}, {64, 256}, {512, 2048}}) {
        const std::size_t n = sz(rows, cols), n_blk = n / 32u;
        std::vector<float> vals = randn_bf16(rng, n, 0.5);
        for (int j = 0; j < 32; ++j) vals[sz(j)] = (j & 1) ? -0.0f : 0.0f;
        if (n_blk >= 2) std::fill_n(&vals[32], 32, 1e-10f);
        if (n_blk >= 3) { std::fill_n(&vals[64], 32, 0.0f); vals[64 + 13] = -5.0f; }
        if (n_blk >= 4) for (int j = 0; j < 32; ++j) vals[96u + sz(j)] = (j % 2 == 0 ? 80.0f : -80.0f);
        if (n_blk >= 5) for (int j = 0; j < 32; ++j) vals[128u + sz(j)] = (j & 1) ? -1e12f : 1e12f;
        if (n_blk >= 6) {
            for (int j = 0; j < 32; ++j) {
                vals[160u + sz(j)] = (j % 3 == 0) ? std::numeric_limits<float>::quiet_NaN()
                                                  : ((j % 3 == 1) ? std::numeric_limits<float>::infinity()
                                                                  : -std::numeric_limits<float>::infinity());
            }
        }
        const auto in_bf16 = to_bf16(vals);
        for (std::size_t i = 0; i < n; ++i) vals[i] = bf16_to_f32(in_bf16[i]);

        DeviceArray<uint16_t> d_in(in_bf16), d_out(n);
        DeviceArray<uint8_t> d_q8(n_blk * sizeof(kq::BlockQ8_0));
        d_q8.poison(0xFF, ctx.stream.get());
        d_out.poison_nan(ctx.stream.get());
        dense::pack_bf16_to_q8_0(d_in.get(), rows, cols, d_q8.get(), ctx.stream.get());
        dense::dequant_rows({d_q8.get(), nullptr, nullptr, nullptr, rows, cols, 0, weights::DenseFormat::q8_0},
                            d_out.get(), ctx.stream.get());
        ctx.sync();

        const auto raw_q8 = d_q8.download();
        const auto out_bf16 = d_out.download();
        auto read_blk = [&](std::size_t b) {
            kq::BlockQ8_0 blk{};
            std::memcpy(&blk, raw_q8.data() + b * sizeof(blk), sizeof(blk));
            return blk;
        };
        auto is_zero_blk = [](const kq::BlockQ8_0& blk) {
            bool z = (blk.d == 0u);
            for (int8_t q : blk.qs) z &= (q == 0);
            return z;
        };
        bool edge_ok = is_zero_blk(read_blk(0));
        if (n_blk >= 2) edge_ok &= is_zero_blk(read_blk(1));
        if (n_blk >= 5) {
            const auto cb = read_blk(4);
            edge_ok &= (cb.d == f32_to_f16(65504.0f));
            for (int j = 0; j < 32; ++j) edge_ok &= (cb.qs[j] == ((j & 1) ? -127 : 127));
        }
        if (n_blk >= 6) edge_ok &= is_zero_blk(read_blk(5));

        double err2 = 0.0, ref2 = 0.0;
        bool finite_ok = true;
        int cpu_mm = 0;
        float blk_f32[32];
        for (std::size_t b = 0; b < n_blk; ++b) {
            kq::dequant_block(read_blk(b), blk_f32);
            for (int j = 0; j < 32; ++j) {
                const std::size_t idx = b * 32u + sz(j);
                const float got = bf16_to_f32(out_bf16[idx]);
                finite_ok &= std::isfinite(got);
                cpu_mm += (out_bf16[idx] != f32_to_bf16(blk_f32[j]));
                if (b != 4u && b != 5u) {
                    const double d = static_cast<double>(got) - vals[idx];
                    err2 += d * d;
                    ref2 += static_cast<double>(vals[idx]) * vals[idx];
                }
            }
        }
        const double l2 = ref2 > 0.0 ? std::sqrt(err2 / ref2) : std::sqrt(err2);
        const bool case_ok = edge_ok && finite_ok && cpu_mm == 0 && l2 < 0.005;
        std::printf("%s pack_bf16_to_q8_0 [%d,%d]: rel_l2=%.6f edge_ok=%d cpu_mismatch=%d\n",
                    case_ok ? "PASS" : "FAIL", rows, cols, l2, edge_ok ? 1 : 0, cpu_mm);
        ok &= case_ok;
    }
    return ok;
}

bool test_w8a8_gemm(const GpuContext& ctx, Rng& rng) {
    if (ctx.facts.cc_major < 8) return true;
    struct Shape { int m, n, k, ldx, ldw, ldy, force_sms; };
    const Shape shapes[] = {
        {1, 1, 32, 32, 32, 1, 0},       {17, 13, 96, 112, 112, 19, 0},
        {65, 129, 160, 160, 160, 136, 0}, {128, 260, 256, 256, 256, 260, 4},
        {256, 128, 256, 256, 256, 128, 4}, {256, 256, 256, 256, 256, 256, 4},
        {137, 264, 320, 352, 336, 272, 4},
    };
    bool ok = true;
    for (const Shape& tc : shapes) {
        for (bool sign_mag : {false, true}) {
            std::vector<int8_t> h_x(sz(tc.m, tc.ldx), 0), h_wi(sz(tc.n, tc.ldw), 0);
            std::vector<uint8_t> h_wr(sz(tc.n, tc.ldw), 0);
            const auto h_sx = rand_uniform_vec(rng, sz(tc.m), 0.01, 0.25),
                       h_sw = rand_uniform_vec(rng, sz(tc.n), 0.01, 0.25);
            for (int r = 0; r < tc.m; ++r) {
                for (int c = 0; c < tc.k; ++c) h_x[sz(r, tc.ldx) + sz(c)] = static_cast<int8_t>(static_cast<int>(rng.next() % 255) - 127);
            }
            for (int r = 0; r < tc.n; ++r) {
                for (int c = 0; c < tc.k; c += 4) {
                    int q[4];
                    for (int j = 0; j < 4; ++j) { q[j] = static_cast<int>(rng.next() % 255) - 127; h_wi[sz(r, tc.ldw) + sz(c + j)] = static_cast<int8_t>(q[j]); }
                    if (sign_mag) pack_int8_sm(q, &h_wr[sz(r, tc.ldw) + sz(c)]);
                    else std::memcpy(&h_wr[sz(r, tc.ldw) + sz(c)], &h_wi[sz(r, tc.ldw) + sz(c)], 4);
                }
            }
            DeviceArray<int8_t> d_x(h_x);
            DeviceArray<uint8_t> d_w(h_wr);
            DeviceArray<float> d_sx(h_sx), d_sw(h_sw);
            DeviceArray<uint16_t> d_y(sz(tc.m, tc.ldy));
            d_y.poison_nan(ctx.stream.get());
            gpu::Facts facts = ctx.facts;
            if (tc.force_sms > 0) facts.sms = tc.force_sms;
            SEPPIA_TEST_CHECK(dense::supports_w8a8_gemm(tc.m, tc.n, tc.k, tc.ldx, tc.ldw, tc.ldy, facts));
            dense::w8a8_gemm({d_x.get(), tc.ldx, d_w.get(), tc.ldw, d_sx.get(), d_sw.get(),
                              d_y.get(), tc.ldy, tc.m, tc.n, tc.k, sign_mag},
                             facts, ctx.stream.get());
            ctx.sync();
            const auto got = d_y.download();
            int mm = 0;
            for (int r = 0; r < tc.m; ++r) {
                for (int c = 0; c < tc.n; ++c) {
                    int32_t acc = 0;
                    for (int j = 0; j < tc.k; ++j) acc += static_cast<int32_t>(h_x[sz(r, tc.ldx) + sz(j)]) * h_wi[sz(c, tc.ldw) + sz(j)];
                    mm += (got[sz(r, tc.ldy) + sz(c)] != f32_to_bf16(static_cast<float>(acc) * (h_sx[sz(r)] * h_sw[sz(c)])));
                }
            }
            std::printf("%s w8a8_gemm M=%d N=%d K=%d ldy=%d sm=%d: mismatches=%d\n",
                        mm == 0 ? "PASS" : "FAIL", tc.m, tc.n, tc.k, tc.ldy, int(sign_mag), mm);
            ok &= (mm == 0);
        }
    }
    return ok;
}

bool test_dequant_int8_rows(const GpuContext& ctx, Rng& rng) {
    using F = weights::DenseFormat;
    bool ok = true;
    auto check_case = [&](const weights::Dense& w, const std::vector<double>& ref, const char* kind,
                          double rel_extra) {
        DeviceArray<int8_t> d_q(sz(w.rows, w.cols));
        DeviceArray<float> d_s(sz(w.rows));
        dense::dequant_int8_rows(w, d_q.get(), d_s.get(), ctx.stream.get());
        ctx.sync();
        const auto h_q = d_q.download();
        const auto h_s = d_s.download();
        bool case_ok = true;
        double max_err = 0.0;
        for (int r = 0; r < w.rows; ++r) {
            const double bar = 0.51 * static_cast<double>(h_s[sz(r)]) + 1e-4;
            for (int c = 0; c < w.cols; ++c) {
                const std::size_t idx = sz(r, w.cols) + sz(c);
                const double err = std::fabs(static_cast<double>(h_q[idx]) * h_s[sz(r)] - ref[idx]);
                max_err = std::max(max_err, err);
                if (err > bar + rel_extra * std::fabs(ref[idx])) case_ok = false;
            }
        }
        const auto fn = weights::name_of(w.format);
        std::printf("%s dequant_int8_rows %s %.*s [%d,%d]: max_err=%.6f\n",
                    case_ok ? "PASS" : "FAIL", kind, static_cast<int>(fn.size()), fn.data(),
                    w.rows, w.cols, max_err);
        ok &= case_ok;
    };

    for (F fmt : {F::q4_0, F::q5_0, F::q8_0, F::q4_k, F::q5_k, F::q6_k, F::iq4_nl, F::iq4_xs,
                  F::int4, F::int8}) {
        const DenseMat m = make_dense(rng, 73, 256, fmt, 0.35);
        check_case(m.desc(), m.ref_vals, "row_major", 0.0);
    }
    {
        Rng q23_rng(20261231ULL);
        for (F fmt : {F::q2_k, F::q3_k}) {
            const DenseMat m = make_dense(q23_rng, 73, 256, fmt, 0.35);
            check_case(m.desc(), m.ref_vals, "row_major", 0.0);
        }
    }
    for (int rows : {73, 256}) {
        for (int cols : {256, 512}) {
            for (F fmt : {F::q8_0, F::q4_k, F::q5_k, F::q6_k, F::iq4_xs}) {
                const DenseMat m = make_dense(rng, rows, cols, fmt, 0.35);
                DeviceArray<uint8_t> d_packed;
                const weights::Dense w = repack_s8tc(ctx, m, d_packed);
                DeviceArray<uint16_t> d_bf(sz(rows, cols));
                dense::dequant_rows(w, d_bf.get(), ctx.stream.get());
                ctx.sync();
                check_case(w, to_f64_vec(bf16_download(d_bf)), "s8tc", 0.01);
            }
        }
    }
    return ok;
}

bool test_mx_decode_and_block_formats(const GpuContext& ctx, Rng& rng) {
    using F = weights::DenseFormat;
    bool ok = true;
    constexpr uint8_t k_e4m3_vals[16] = {
        0x00u, 0x38u, 0x3Cu, 0x40u, 0x44u, 0x48u, 0x4Cu, 0x50u,
        0x80u, 0xB8u, 0xBCu, 0xC0u, 0xC4u, 0xC8u, 0xCCu, 0xD0u,
    };
    auto e4m3_to_f64 = [](uint8_t u) -> double { return static_cast<double>(fp8_e4m3_to_f32(u)); };
    auto make_block_mat = [&](F fmt, int rows, int cols, std::vector<uint8_t>& data_h,
                              std::vector<uint8_t>& sc_u8_h, std::vector<float>& sc_f32_h,
                              std::vector<double>& ref_w, float global_scale = 1.0f) {
        ref_w.assign(sz(rows, cols), 0.0);
        if (fmt == F::bf16) {
            const auto vals = randn_bf16(rng, sz(rows, cols), 0.3);
            const auto bf = to_bf16(vals);
            data_h.resize(bf.size() * sizeof(uint16_t));
            std::memcpy(data_h.data(), bf.data(), data_h.size());
            for (std::size_t i = 0; i < vals.size(); ++i) ref_w[i] = static_cast<double>(vals[i]);
            return;
        }
        if (fmt == F::nvfp4) {
            constexpr double k_e2m1[16] = {0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
                                           -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0};
            data_h.resize(sz(rows, cols / 2));
            sc_u8_h.resize(sz(rows, cols / 16));
            for (int r = 0; r < rows; ++r) {
                for (int b = 0; b < cols / 16; ++b) {
                    const uint8_t sb = static_cast<uint8_t>(0x30u + (rng.next() & 0x1Fu));
                    sc_u8_h[sz(r, cols / 16) + sz(b)] = sb;
                    const double s = static_cast<double>(fp8_e4m3_to_f32(sb)) * global_scale;
                    for (int j = 0; j < 8; ++j) {
                        const uint8_t lo = static_cast<uint8_t>(rng.next() & 0x0Fu);
                        const uint8_t hi = static_cast<uint8_t>(rng.next() & 0x0Fu);
                        data_h[sz(r, cols / 2) + sz(b * 8 + j)] = static_cast<uint8_t>(lo | (hi << 4));
                        ref_w[sz(r, cols) + sz(b * 16 + 2 * j + 0)] = k_e2m1[lo] * s;
                        ref_w[sz(r, cols) + sz(b * 16 + 2 * j + 1)] = k_e2m1[hi] * s;
                    }
                }
            }
            return;
        }
        data_h.resize(sz(rows, cols));
        for (uint8_t& c : data_h) c = k_e4m3_vals[rng.next() & 15u];
        if (fmt == F::mxfp8 || fmt == F::mxfp8_block32) {
            const int sc_rows = (fmt == F::mxfp8_block32) ? ((rows + 31) / 32) : rows;
            const int sc_cols = (cols + 31) / 32;
            sc_u8_h.resize(sz(sc_rows, sc_cols));
            for (uint8_t& s : sc_u8_h) s = static_cast<uint8_t>(122 + (rng.next() & 7u));
            for (int r = 0; r < rows; ++r) {
                const int sr = (fmt == F::mxfp8_block32) ? (r >> 5) : r;
                for (int c = 0; c < cols; ++c) {
                    const double sc = static_cast<double>(
                        seppia::ue8m0_to_f32(sc_u8_h[sz(sr, sc_cols) + sz(c >> 5)]));
                    ref_w[sz(r, cols) + sz(c)] = e4m3_to_f64(data_h[sz(r, cols) + sz(c)]) * sc;
                }
            }
        } else {
            const int sc_rows = (rows + 127) / 128;
            const int sc_cols = (cols + 127) / 128;
            sc_f32_h.resize(sz(sc_rows, sc_cols));
            for (float& s : sc_f32_h) s = static_cast<float>(0.02 + 0.08 * ((rng.next() & 15u) / 15.0));
            for (int r = 0; r < rows; ++r) {
                for (int c = 0; c < cols; ++c) {
                    const double sc = static_cast<double>(sc_f32_h[sz(r >> 7, sc_cols) + sz(c >> 7)]);
                    ref_w[sz(r, cols) + sz(c)] = e4m3_to_f64(data_h[sz(r, cols) + sz(c)]) * sc;
                }
            }
        }
    };

    // 1. dequant_rows exactness for all 4 new dense block formats on odd/partial-tile shapes.
    struct DqCase { F fmt; int rows, cols; float gscale; };
    for (const DqCase& tc : {DqCase{F::mxfp8, 33, 256, 1.0f},
                             DqCase{F::mxfp8_block32, 33, 288, 1.0f},
                             DqCase{F::fp8_block, 129, 160, 1.0f},
                             DqCase{F::nvfp4, 33, 128, 0.25f}}) {
        std::vector<uint8_t> d_h, s8_h;
        std::vector<float> sf_h;
        std::vector<double> ref_w;
        make_block_mat(tc.fmt, tc.rows, tc.cols, d_h, s8_h, sf_h, ref_w, tc.gscale);
        DeviceArray<uint8_t> d_w(d_h);
        DeviceArray<uint8_t> d_s8(s8_h.empty() ? std::vector<uint8_t>{0u} : s8_h);
        DeviceArray<float> d_sf(sf_h.empty() ? std::vector<float>{0.0f} : sf_h);
        weights::Dense w{};
        w.data = d_w.get();
        w.scales = (tc.fmt == F::fp8_block) ? static_cast<const void*>(d_sf.get())
                                            : static_cast<const void*>(d_s8.get());
        w.rows = tc.rows;
        w.cols = tc.cols;
        w.format = tc.fmt;
        w.global_scale = tc.gscale;
        DeviceArray<uint16_t> d_out(sz(tc.rows, tc.cols));
        dense::dequant_rows(w, d_out.get(), ctx.stream.get());
        ctx.sync();
        const auto got = bf16_download(d_out);
        const double l2 = rel_l2(got, ref_w);
        const bool pass = std::isfinite(l2) && l2 < 5e-3;
        const auto fn = weights::name_of(tc.fmt);
        std::printf("%s dequant_rows %.*s [%d,%d]: rel_l2=%.6f\n", pass ? "PASS" : "FAIL",
                    static_cast<int>(fn.size()), fn.data(), tc.rows, tc.cols, l2);
        ok &= pass;
    }

    // 2. mx_decode m16n8k16 parity across formats, m={1,3,8}, odd rows/cols, WPB=8==WPB=32, fused==sep, zero row.
    struct MxCase { F fmt; int rows, cols; float gscale; };
    for (const MxCase& tc : {MxCase{F::mxfp8, 256, 512, 1.0f},
                             MxCase{F::mxfp8, 33, 256, 1.0f},
                             MxCase{F::mxfp8_block32, 33, 288, 1.0f},
                             MxCase{F::mxfp8_block32, 256, 512, 1.0f},
                             MxCase{F::fp8_block, 129, 160, 1.0f},
                             MxCase{F::fp8_block, 256, 512, 1.0f},
                             MxCase{F::nvfp4, 33, 144, 0.25f},
                             MxCase{F::nvfp4, 129, 272, 1.75f},
                             MxCase{F::nvfp4, 768, 160, 0.5f},
                             MxCase{F::bf16, 768, 272, 1.0f}}) {
        std::vector<uint8_t> d_h, s8_h;
        std::vector<float> sf_h;
        std::vector<double> ref_w;
        make_block_mat(tc.fmt, tc.rows, tc.cols, d_h, s8_h, sf_h, ref_w, tc.gscale);
        DeviceArray<uint8_t> d_w(d_h);
        DeviceArray<uint8_t> d_s8(s8_h.empty() ? std::vector<uint8_t>{0u} : s8_h);
        DeviceArray<float> d_sf(sf_h.empty() ? std::vector<float>{0.0f} : sf_h);
        weights::Dense w{};
        w.data = d_w.get();
        w.scales = (tc.fmt == F::bf16) ? nullptr
                                       : ((tc.fmt == F::fp8_block)
                                              ? static_cast<const void*>(d_sf.get())
                                              : static_cast<const void*>(d_s8.get()));
        w.rows = tc.rows;
        w.cols = tc.cols;
        w.format = tc.fmt;
        w.global_scale = tc.gscale;
        gpu::Paths paths = ctx.paths;
        paths.dense_m1 = gpu::DenseM1Path::tensor_core;
        for (int m : {1, 3, 8}) {
            auto x = randn_bf16(rng, sz(m, tc.cols), 0.5);
            if (m == 3) std::fill_n(&x[sz(1, tc.cols)], tc.cols, 0.0f);
            DeviceArray<uint16_t> d_x(to_bf16(x));
            DeviceArray<uint16_t> d_y8(sz(m, tc.rows)), d_y16(sz(m, tc.rows)),
                d_y32(sz(m, tc.rows));
            gpu::Facts f_wpb8 = ctx.facts;
            f_wpb8.sms = 128;
            gpu::Facts f_wpb16 = ctx.facts;
            f_wpb16.sms = 12;
            gpu::Facts f_wpb32 = ctx.facts;
            f_wpb32.sms = 1;
            dense::mx_mma_bf16(d_x.get(), m, w, d_y8.get(), f_wpb8, paths, ctx.stream.get());
            dense::mx_mma_bf16(d_x.get(), m, w, d_y16.get(), f_wpb16, paths, ctx.stream.get());
            dense::mx_mma_bf16(d_x.get(), m, w, d_y32.get(), f_wpb32, paths, ctx.stream.get());
            ctx.sync();
            const auto raw8 = d_y8.download();
            const auto raw16 = d_y16.download();
            const auto raw32 = d_y32.download();
            const bool bit_eq = (raw8 == raw16) && (raw8 == raw32);
            const auto got = bf16_download(d_y8);
            std::vector<double> ref(sz(m, tc.rows), 0.0);
            for (int mi = 0; mi < m; ++mi) {
                for (int r = 0; r < tc.rows; ++r) {
                    double acc = 0.0;
                    for (int c = 0; c < tc.cols; ++c) {
                        acc += static_cast<double>(x[sz(mi, tc.cols) + sz(c)]) *
                               ref_w[sz(r, tc.cols) + sz(c)];
                    }
                    ref[sz(mi, tc.rows) + sz(r)] = acc;
                }
            }
            bool zero_ok = true;
            if (m == 3) {
                for (int r = 0; r < tc.rows; ++r) {
                    if (got[sz(1, tc.rows) + sz(r)] != 0.0f) zero_ok = false;
                }
            }
            const double l2 = rel_l2(got, ref);
            const bool pass = bit_eq && zero_ok && std::isfinite(l2) && l2 < 5e-3;
            const auto fn = weights::name_of(tc.fmt);
            std::printf("%s mx_decode %.*s [%d,%d] M=%d: rel_l2=%.6f wpb8==wpb16==wpb32=%d zero=%d\n",
                        pass ? "PASS" : "FAIL", static_cast<int>(fn.size()), fn.data(), tc.rows,
                        tc.cols, m, l2, int(bit_eq), int(zero_ok));
            ok &= pass;
        }
    }

    // 3. Fused mx_mma_gate_up_bf16 vs two separate mx_mma_bf16 + swiglu_split (memcmp == 0).
    for (F fmt : {F::mxfp8, F::mxfp8_block32, F::fp8_block, F::nvfp4, F::bf16}) {
        constexpr int k_rows = 129, k_cols = 256, k_m = 4;
        const float gs_g = (fmt == F::nvfp4) ? 0.35f : 1.0f;
        const float gs_u = (fmt == F::nvfp4) ? 1.40f : 1.0f;
        std::vector<uint8_t> dg_h, sg8_h, du_h, su8_h;
        std::vector<float> sgf_h, suf_h;
        std::vector<double> ref_g, ref_u;
        make_block_mat(fmt, k_rows, k_cols, dg_h, sg8_h, sgf_h, ref_g, gs_g);
        make_block_mat(fmt, k_rows, k_cols, du_h, su8_h, suf_h, ref_u, gs_u);
        DeviceArray<uint8_t> d_wg(dg_h), d_wu(du_h);
        DeviceArray<uint8_t> d_sg8(sg8_h.empty() ? std::vector<uint8_t>{0u} : sg8_h);
        DeviceArray<uint8_t> d_su8(su8_h.empty() ? std::vector<uint8_t>{0u} : su8_h);
        DeviceArray<float> d_sgf(sgf_h.empty() ? std::vector<float>{0.0f} : sgf_h);
        DeviceArray<float> d_suf(suf_h.empty() ? std::vector<float>{0.0f} : suf_h);
        weights::Dense wg{}, wu{};
        wg.data = d_wg.get();
        wg.scales = (fmt == F::bf16) ? nullptr
                                     : ((fmt == F::fp8_block) ? static_cast<const void*>(d_sgf.get())
                                                              : static_cast<const void*>(d_sg8.get()));
        wg.rows = k_rows;
        wg.cols = k_cols;
        wg.format = fmt;
        wg.global_scale = gs_g;
        wu.data = d_wu.get();
        wu.scales = (fmt == F::bf16) ? nullptr
                                     : ((fmt == F::fp8_block) ? static_cast<const void*>(d_suf.get())
                                                              : static_cast<const void*>(d_su8.get()));
        wu.rows = k_rows;
        wu.cols = k_cols;
        wu.format = fmt;
        wu.global_scale = gs_u;
        gpu::Paths paths = ctx.paths;
        paths.dense_m1 = gpu::DenseM1Path::tensor_core;
        DeviceArray<uint16_t> d_x(to_bf16(randn_bf16(rng, sz(k_m, k_cols), 0.5)));
        DeviceArray<uint16_t> d_g(sz(k_m, k_rows)), d_u(sz(k_m, k_rows)), d_fus(sz(k_m, k_rows));
        dense::mx_mma_bf16(d_x.get(), k_m, wg, d_g.get(), ctx.facts, paths, ctx.stream.get());
        dense::mx_mma_bf16(d_x.get(), k_m, wu, d_u.get(), ctx.facts, paths, ctx.stream.get());
        dense::mx_mma_gate_up_bf16(d_x.get(), k_m, wg, wu, d_fus.get(), ctx.facts, paths,
                                   ctx.stream.get());
        ctx.sync();
        const auto h_g = bf16_download(d_g);
        const auto h_u = bf16_download(d_u);
        const auto h_fus = d_fus.download();
        std::vector<uint16_t> h_sep(h_fus.size());
        for (std::size_t i = 0; i < h_fus.size(); ++i) {
            const float gv = h_g[i];
            const float uv = h_u[i];
            h_sep[i] = f32_to_bf16((gv / (1.0f + std::exp(-gv))) * uv);
        }
        const bool bit_eq = (h_sep == h_fus);
        const auto fn = weights::name_of(fmt);
        std::printf("%s mx_decode gate_up %.*s [%d,%d] M=%d: fused==sep(%d)\n",
                    bit_eq ? "PASS" : "FAIL", static_cast<int>(fn.size()), fn.data(), k_rows,
                    k_cols, k_m, int(bit_eq));
        ok &= bit_eq;
    }

    // 4. mx_decode fast M=1 GEMV + M=4/8 split-K workspace parity on Qwen4-like sm_120 (170 SM) shapes.
    {
        gpu::Facts f_5090 = ctx.facts;
        f_5090.sms = 170;
        gpu::Paths paths = ctx.paths;
        paths.dense_m1 = gpu::DenseM1Path::tensor_core;
        struct SplitCase {
            F fmt;
            int rows;
            int cols;
            bool pair;
            float gs_g;
            float gs_u;
        };
        for (const SplitCase& tc : {SplitCase{F::mxfp8, 260, 1024, false, 1.0f, 1.0f},
                                    SplitCase{F::mxfp8, 64, 2048, false, 1.0f, 1.0f},
                                    SplitCase{F::mxfp8, 512, 2048, true, 1.0f, 1.0f},
                                    SplitCase{F::mxfp8, 512, 512, false, 1.0f, 1.0f},
                                    SplitCase{F::nvfp4, 512, 2048, false, 0.35f, 1.0f},
                                    SplitCase{F::nvfp4, 512, 2048, true, 0.35f, 1.40f},
                                    SplitCase{F::nvfp4, 2048, 512, false, 0.50f, 1.0f},
                                    SplitCase{F::nvfp4, 2048, 1024, false, 0.75f, 1.0f},
                                    SplitCase{F::nvfp4, 2048, 1024, true, 0.45f, 1.25f},
                                    SplitCase{F::nvfp4, 260, 768, false, 0.60f, 1.0f}}) {
            std::vector<uint8_t> dg_h, sg_h, du_h, su_h;
            std::vector<float> sgf_h, suf_h;
            std::vector<double> ref_g, ref_u;
            make_block_mat(tc.fmt, tc.rows, tc.cols, dg_h, sg_h, sgf_h, ref_g, tc.gs_g);
            if (tc.pair) {
                make_block_mat(tc.fmt, tc.rows, tc.cols, du_h, su_h, suf_h, ref_u, tc.gs_u);
            }
            DeviceArray<uint8_t> d_wg(dg_h), d_sg(sg_h);
            DeviceArray<uint8_t> d_wu(tc.pair ? du_h : std::vector<uint8_t>{0u});
            DeviceArray<uint8_t> d_su(tc.pair ? su_h : std::vector<uint8_t>{0u});
            weights::Dense wg{};
            wg.data = d_wg.get();
            wg.scales = d_sg.get();
            wg.rows = tc.rows;
            wg.cols = tc.cols;
            wg.format = tc.fmt;
            wg.global_scale = tc.gs_g;
            weights::Dense wu = wg;
            wu.data = d_wu.get();
            wu.scales = d_su.get();
            wu.global_scale = tc.gs_u;

            for (int m : {1, 2, 4, 8}) {
                const auto x = randn_bf16(rng, sz(m, tc.cols), 0.5);
                DeviceArray<uint16_t> d_x(to_bf16(x));
                DeviceArray<uint16_t> d_y(sz(m, tc.rows));
                const std::size_t ws_b =
                    dense::mx_mma_scratch_bytes(tc.rows, tc.cols, m, f_5090, tc.pair);
                DeviceArray<uint8_t> d_ws(ws_b > 0 ? ws_b : 256u);
                const dense::MxMmaWorkspace mws{ws_b > 0 ? d_ws.get() : nullptr, ws_b};
                if (tc.pair) {
                    dense::mx_mma_gate_up_bf16(d_x.get(), m, wg, wu, d_y.get(), f_5090, paths,
                                               ctx.stream.get(), mws);
                } else {
                    dense::mx_mma_bf16(d_x.get(), m, wg, d_y.get(), f_5090, paths,
                                       ctx.stream.get(), mws);
                }
                ctx.sync();
                const auto got = bf16_download(d_y);
                std::vector<double> ref(sz(m, tc.rows), 0.0);
                for (int mi = 0; mi < m; ++mi) {
                    for (int r = 0; r < tc.rows; ++r) {
                        double ag = 0.0;
                        double au = 0.0;
                        for (int c = 0; c < tc.cols; ++c) {
                            const double xv = static_cast<double>(x[sz(mi, tc.cols) + sz(c)]);
                            ag += xv * ref_g[sz(r, tc.cols) + sz(c)];
                            if (tc.pair) au += xv * ref_u[sz(r, tc.cols) + sz(c)];
                        }
                        ref[sz(mi, tc.rows) + sz(r)] =
                            tc.pair ? ((ag / (1.0 + std::exp(-ag))) * au) : ag;
                    }
                }
                const double l2 = rel_l2(got, ref);
                const bool pass = std::isfinite(l2) && l2 < 5e-3;
                const auto fn = weights::name_of(tc.fmt);
                std::printf("%s mx_decode %.*s splitk%s [%d,%d] M=%d ws=%zu: rel_l2=%.6f\n",
                            pass ? "PASS" : "FAIL", static_cast<int>(fn.size()), fn.data(),
                            tc.pair ? "_pair" : "", tc.rows, tc.cols, m, ws_b, l2);
                ok &= pass;
            }
        }
    }

    {
        alignas(16) uint8_t fake_w[16]{};
        alignas(16) float fake_s[4]{};
        weights::Dense dummy{};
        dummy.data = fake_w;
        dummy.scales = fake_s;
        dummy.rows = 128;
        dummy.cols = 128;
        dummy.format = F::mxfp8;
        if (!ctx.facts.has_block_scaled_mma) {
            SEPPIA_TEST_CHECK(!dense::supports_block_gemm_120a(dummy, 32, ctx.facts, ctx.paths));
        }
#if defined(SEPPIA_HAS_SM120A)
        gpu::Facts sm120_facts = ctx.facts;
        sm120_facts.has_block_scaled_mma = true;
        sm120_facts.sms = 170;
        sm120_facts.smem_block_optin_bytes = 101376;
        gpu::Paths sm120_paths = ctx.paths;
        sm120_paths.dense_mma = gpu::DenseMmaPath::block_scaled_120a;
        weights::Dense fp8_w = dummy;
        fp8_w.format = F::fp8;
        SEPPIA_TEST_CHECK(!dense::supports_block_gemm_120a(fp8_w, 32, sm120_facts, sm120_paths));
        SEPPIA_TEST_CHECK(dense::supports_block_gemm_120a(fp8_w, 48, sm120_facts, sm120_paths));
        SEPPIA_TEST_CHECK(!dense::supports_block_gemm_120a(fp8_w, 64, sm120_facts, sm120_paths));
        SEPPIA_TEST_CHECK(!dense::supports_block_gemm_120a(fp8_w, 4096, sm120_facts, sm120_paths));
        SEPPIA_TEST_CHECK(dense::supports_block_gemm_120a(dummy, 4096, sm120_facts, sm120_paths));
        weights::Dense mx_swz = dummy;
        mx_swz.rows = 2048;
        mx_swz.cols = 256;
        mx_swz.swizzled_scales = fake_s;
        for (int m : {1, 8}) {
            SEPPIA_TEST_CHECK(!dense::supports_block_gemm_120a(mx_swz, m, sm120_facts, sm120_paths));
            SEPPIA_TEST_CHECK(!dense::supports_mxfp8_cublaslt_shape(mx_swz, m, sm120_facts));
        }
        for (int m : {9, 12, 15}) {
            SEPPIA_TEST_CHECK(dense::supports_block_gemm_120a(mx_swz, m, sm120_facts, sm120_paths));
            SEPPIA_TEST_CHECK(!dense::supports_mxfp8_cublaslt_shape(mx_swz, m, sm120_facts));
        }
        for (int m : {16, 20, 24, 32, 48, 64}) {
            SEPPIA_TEST_CHECK(!dense::supports_block_gemm_120a(mx_swz, m, sm120_facts, sm120_paths));
            SEPPIA_TEST_CHECK(dense::supports_mxfp8_cublaslt_shape(mx_swz, m, sm120_facts));
        }
        weights::Dense mx_mid = mx_swz;
        mx_mid.rows = 9216;
        for (int m : {16, 24, 32}) {
            SEPPIA_TEST_CHECK(dense::supports_block_gemm_120a(mx_mid, m, sm120_facts, sm120_paths));
            SEPPIA_TEST_CHECK(!dense::supports_mxfp8_cublaslt_shape(mx_mid, m, sm120_facts));
        }
        for (int m : {48, 64}) {
            SEPPIA_TEST_CHECK(!dense::supports_block_gemm_120a(mx_mid, m, sm120_facts, sm120_paths));
            SEPPIA_TEST_CHECK(dense::supports_mxfp8_cublaslt_shape(mx_mid, m, sm120_facts));
        }
        weights::Dense mx_wide = mx_swz;
        mx_wide.rows = 12288;
        for (int m : {16, 32, 48, 64}) {
            SEPPIA_TEST_CHECK(
                dense::supports_block_gemm_120a(mx_wide, m, sm120_facts, sm120_paths));
            SEPPIA_TEST_CHECK(!dense::supports_mxfp8_cublaslt_shape(mx_wide, m, sm120_facts));
        }
        SEPPIA_TEST_CHECK(!dense::supports_block_gemm_120a(mx_wide, 96, sm120_facts, sm120_paths));
        SEPPIA_TEST_CHECK(dense::supports_mxfp8_cublaslt_shape(mx_wide, 96, sm120_facts));
        weights::Dense mx_narrow = mx_swz;
        mx_narrow.cols = 128;
        SEPPIA_TEST_CHECK(!dense::supports_mxfp8_cublaslt_shape(mx_narrow, 16, sm120_facts));
        SEPPIA_TEST_CHECK(dense::supports_block_gemm_120a(mx_narrow, 16, sm120_facts, sm120_paths));
        SEPPIA_TEST_CHECK(dense::supports_block_gemm_120a(mx_narrow, 64, sm120_facts, sm120_paths));
        weights::Dense nvfp4_w = dummy;
        nvfp4_w.format = F::nvfp4;
        nvfp4_w.rows = 512;
        nvfp4_w.cols = 2048;
        for (int m : {1, 2, 4, 8}) {
            SEPPIA_TEST_CHECK(!dense::supports_block_gemm_120a(nvfp4_w, m, sm120_facts, sm120_paths));
            SEPPIA_TEST_CHECK(dense::supports_mx_mma(nvfp4_w, m, sm120_facts, sm120_paths));
        }
        for (int m : {9, 16, 32}) {
            SEPPIA_TEST_CHECK(dense::supports_block_gemm_120a(nvfp4_w, m, sm120_facts, sm120_paths));
        }
        weights::Dense nvfp4_head = nvfp4_w;
        nvfp4_head.rows = 248320;
        SEPPIA_TEST_CHECK(!dense::supports_block_gemm_120a(nvfp4_head, 1, sm120_facts, sm120_paths));
        SEPPIA_TEST_CHECK(dense::supports_mx_mma(nvfp4_head, 1, sm120_facts, sm120_paths));
        for (int m : {2, 4, 8, 16, 32}) {
            SEPPIA_TEST_CHECK(
                dense::supports_block_gemm_120a(nvfp4_head, m, sm120_facts, sm120_paths));
        }
        gpu::Facts gb10_facts = sm120_facts;
        gb10_facts.sms = 48;
        weights::Dense nvfp4_med = nvfp4_w;
        nvfp4_med.rows = 8192;
        SEPPIA_TEST_CHECK(!dense::supports_block_gemm_120a(nvfp4_med, 1, gb10_facts, sm120_paths));
        for (int m : {2, 4, 8}) {
            SEPPIA_TEST_CHECK(dense::supports_block_gemm_120a(nvfp4_med, m, gb10_facts, sm120_paths));
            SEPPIA_TEST_CHECK(!dense::supports_block_gemm_120a(nvfp4_med, m, sm120_facts, sm120_paths));
        }
#endif
    }
    return ok;
}

double measure_d2d_sol_gbps(const GpuContext& ctx) {
    constexpr std::size_t k_bytes = 256ULL << 20;
    DeviceArray<uint8_t> src(k_bytes), dst(k_bytes);
    const Stream s = ctx.stream.get();
    for (int i = 0; i < 10; ++i) {
        SEPPIA_TEST_EQ(cudaMemcpyAsync(dst.get(), src.get(), k_bytes, cudaMemcpyDeviceToDevice, s),
                       cudaSuccess);
    }
    ctx.sync();
    cudaEvent_t t0 = nullptr, t1 = nullptr;
    SEPPIA_TEST_EQ(cudaEventCreate(&t0), cudaSuccess);
    SEPPIA_TEST_EQ(cudaEventCreate(&t1), cudaSuccess);
    std::vector<double> gbps;
    for (int r = 0; r < 5; ++r) {
        SEPPIA_TEST_EQ(cudaEventRecord(t0, s), cudaSuccess);
        for (int i = 0; i < 20; ++i) {
            SEPPIA_TEST_EQ(
                cudaMemcpyAsync(dst.get(), src.get(), k_bytes, cudaMemcpyDeviceToDevice, s),
                cudaSuccess);
        }
        SEPPIA_TEST_EQ(cudaEventRecord(t1, s), cudaSuccess);
        SEPPIA_TEST_EQ(cudaEventSynchronize(t1), cudaSuccess);
        float ms = 0.0f;
        SEPPIA_TEST_EQ(cudaEventElapsedTime(&ms, t0, t1), cudaSuccess);
        gbps.push_back((static_cast<double>(k_bytes) * 2.0 * 20.0) / (ms * 1e6));
    }
    std::sort(gbps.begin(), gbps.end());
    SEPPIA_TEST_EQ(cudaEventDestroy(t0), cudaSuccess);
    SEPPIA_TEST_EQ(cudaEventDestroy(t1), cudaSuccess);
    return gbps[gbps.size() / 2];
}

void run_bf16_roofline_matrix(const GpuContext& ctx) {
    using F = weights::DenseFormat;
    const Stream s = ctx.stream.get();
    dense::q8_1_prewarm_scratch(s);
    const double sol_gbps = measure_d2d_sol_gbps(ctx);
    const std::size_t cold = std::max<std::size_t>(192ULL << 20, 3 * ctx.facts.l2_bytes);
    DeviceArray<uint16_t> x(sz(32, 8192)), out(sz(32, 4096));
    DeviceArray<float> tail(sz(32, 16));
    std::printf("GPU: %s (sm_%d%d, %d SMs, L2=%.1f MiB) | Empirical D2D SOL = %.2f GB/s\n",
                ctx.facts.name.data(), ctx.facts.cc_major, ctx.facts.cc_minor, ctx.facts.sms,
                static_cast<double>(ctx.facts.l2_bytes) / (1024.0 * 1024.0), sol_gbps);
    struct Row { const char* name; int n, k; };
    const Row shapes[] = {{"hc_down_inject", 260, 8192}, {"ssm_beta_alpha", 64, 2048},
                          {"indexer.k_proj", 128, 2048}, {"indexer.q_proj", 512, 2048},
                          {"large_N_2048", 2048, 2048},  {"large_N_4096", 4096, 2048}};
    const int ms[] = {1, 2, 4, 8, 9, 12, 16, 20, 24, 32};
    std::printf("%-16s %5s %5s | %3s | %8s | %8s | %7s | %s\n",
                "Shape", "N", "K", "M", "us", "GB/s", "% SOL", "Path");
    for (const Row& sh : shapes) {
        const std::size_t wb = sz(sh.n, sh.k) * sizeof(uint16_t);
        BenchPool pool(wb, 0, cold);
        for (int m : ms) {
            const bool is_wide = (m > dense::k_max_decode_m);
            const double us = graph_avg_us(s, pool.slots * 2, [&](int it) {
                const weights::Dense wd =
                    pool.desc(it, sh.n, sh.k, F::bf16, weights::DenseLayout::row_major);
                if (is_wide) {
                    dense::gemv_bf16_wide(x.get(), m, sh.k, wd, out.get(), ctx.facts, ctx.paths, s);
                } else {
                    dense::gemv_bf16(x.get(), m, sh.k, wd, out.get(), ctx.facts, ctx.paths, s);
                }
            });
            const std::size_t bytes = wb + sz(m, sh.k + sh.n) * sizeof(uint16_t);
            const double gbps = static_cast<double>(bytes) / (us * 1e3);
            const double pct = 100.0 * gbps / sol_gbps;
            const char* flag = (wb >= (2ULL << 20) && pct < 65.0) ? " [LOW SOL!]" : "";
            std::printf("%-16s %5d %5d | %3d | %8.2f | %8.1f | %6.1f%% | %s%s\n",
                        sh.name, sh.n, sh.k, m, us, gbps, pct,
                        is_wide ? "gemv_bf16_wide" : "gemv_bf16", flag);
        }
        std::printf("\n");
    }
    const std::size_t wb = sz(260, 8192) * sizeof(uint16_t);
    BenchPool pool(wb, 0, cold);
    const dense::SiluQ8Spec spec{256, 4, 0.25f, 2.0f, 0, 1};
    for (int m : ms) {
        const double us = graph_avg_us(s, pool.slots * 2, [&](int it) {
            const weights::Dense wd =
                pool.desc(it, 260, 8192, F::bf16, weights::DenseLayout::row_major);
            dense::gemv_silu_q8(x.get(), m, 8192, wd, spec, false, out.get(), tail.get(),
                                ctx.facts, ctx.paths, s);
        });
        const std::size_t bytes = wb + sz(m, 8192 + 256) * sizeof(uint16_t) + sz(m, 4) * sizeof(float);
        const double gbps = static_cast<double>(bytes) / (us * 1e3);
        std::printf("gemv_silu_q8 [260,8192] M=%2d | %8.2f us | %8.1f GB/s | %6.1f%% SOL\n",
                    m, us, gbps, 100.0 * gbps / sol_gbps);
    }
}

bool test_bf16_splitk_and_wide(const GpuContext& ctx, Rng& rng) {
    using F = weights::DenseFormat;
    const Stream s = ctx.stream.get();
    bool ok = true;
    const std::pair<int, int> shapes[] = {
        {260, 8192}, {64, 2048}, {128, 2048}, {512, 2048}, {2048, 2048}};

    for (const auto& [rows, cols] : shapes) {
        const DenseMat w = make_dense(rng, rows, cols, F::bf16, 0.04);
        const std::vector<float> x = randn_bf16(rng, sz(32, cols), 1.0);
        DeviceArray<uint16_t> dx(to_bf16(x));
        for (int m : {1, 2, 4, 8}) {
            std::vector<double> rnd;
            const std::vector<double> ref = matvec_ref(w, x, m, &rnd);
            for (int sms : {82, 128, 170}) {
                gpu::Facts f = ctx.facts;
                f.sms = sms;
                DeviceArray<uint16_t> ob(sz(m, rows));
                DeviceArray<float> of(sz(m, rows));
                SEPPIA_TEST_CHECK(dense::supports_gemv(w.desc(), m));
                dense::gemv_bf16(dx.get(), m, cols, w.desc(), ob.get(), f, ctx.paths, s);
                dense::gemv(dx.get(), m, cols, w.desc(), of.get(), f, ctx.paths, s);
                ctx.sync();
                char wb[96], wf[96];
                std::snprintf(wb, sizeof(wb), "bf16_splitk gemv_bf16 M=%d [%d,%d] sms=%d", m, rows,
                              cols, sms);
                std::snprintf(wf, sizeof(wf), "bf16_splitk gemv_f32 M=%d [%d,%d] sms=%d", m, rows,
                              cols, sms);
                ok &= OracleCheck{wb, 1.0 / 64.0, 2e-5, 0.02}(bf16_download(ob), ref, &rnd);
                ok &= OracleCheck{wf, 1.0 / 64.0, 2e-5, 0.02}(of.download(), ref, &rnd);
            }
        }
        for (int m : {9, 12, 16, 20, 24, 32}) {
            std::vector<double> rnd;
            const std::vector<double> ref = matvec_ref(w, x, m, &rnd);
            SEPPIA_TEST_CHECK(dense::supports_native_wide_gemv(w.desc(), m));
            for (int sms : {82, 128, 170}) {
                gpu::Facts f = ctx.facts;
                f.sms = sms;
                DeviceArray<uint16_t> ob(sz(m, rows));
                dense::gemv_bf16_wide(dx.get(), m, cols, w.desc(), ob.get(), f, ctx.paths, s);
                ctx.sync();
                char wb[96];
                std::snprintf(wb, sizeof(wb), "bf16_wide M=%d [%d,%d] sms=%d", m, rows, cols, sms);
                ok &= OracleCheck{wb, 1.0 / 64.0, 2e-5, 0.02}(bf16_download(ob), ref, &rnd);
            }
        }
    }

    for (int m : {1, 2, 3, 4, 8, 9, 12, 16, 20, 24}) {
        ok &= test_gemv_silu_q8(ctx, rng, m, 256, 4, 8192, F::bf16, false, false);
    }

    {
        constexpr int k_src = 320, k_silu = 256, k_tail = 4, k_rows = k_silu + k_tail, k_cols = 2048;
        DenseMat wm = make_dense(rng, k_src, k_cols, F::bf16, 0.04);
        std::vector<int32_t> rmap(k_rows);
        for (int r = 0; r < k_rows; ++r) rmap[sz(r)] = static_cast<int32_t>(rng.next() % k_src);
        DeviceArray<int32_t> drmap(rmap);
        wm.row_map = drmap.get();
        const std::vector<float> xm = randn_bf16(rng, sz(16, k_cols), 1.0);
        DeviceArray<uint16_t> dxm(to_bf16(xm)), lo(sz(16, k_silu));
        DeviceArray<float> tl(sz(16, k_tail));
        const dense::SiluQ8Spec spec{k_silu, k_tail, 0.25f, 2.0f, 0, 1};
        dense::gemv_silu_q8(dxm.get(), 16, k_cols, wm.desc(k_rows), spec, false, lo.get(),
                            tl.get(), ctx.facts, ctx.paths, s);
        ctx.sync();
        std::vector<double> ref_lo(sz(16, k_silu)), ref_tl(sz(16, k_tail));
        for (int i = 0; i < 16; ++i) {
            for (int r = 0; r < k_silu; ++r) {
                ref_lo[sz(i, k_silu) + sz(r)] =
                    rbf(silu_f64(wm.dot(rmap[sz(r)], &xm[sz(i, k_cols)]) * spec.pre_scale));
            }
            for (int t = 0; t < k_tail; ++t) {
                ref_tl[sz(i, k_tail) + sz(t)] =
                    spec.tail_scale *
                    sigmoid_f64(wm.dot(rmap[sz(k_silu + t)], &xm[sz(i, k_cols)]) * spec.pre_scale);
            }
        }
        ok &= check_dp4a_parity("bf16_wide silu row_map M=16 lo", bf16_download(lo), ref_lo);
        ok &= check_dp4a_parity("bf16_wide silu row_map M=16 tail", tl.download(), ref_tl);
    }

    const DenseMat wg = make_dense(rng, 260, 8192, F::bf16, 0.04);
    const std::vector<float> xg = randn_bf16(rng, sz(24, 8192), 1.0);
    DeviceArray<uint16_t> dxg(to_bf16(xg));
    for (int m : {1, 4, 8, 16, 24}) {
        DeviceArray<uint16_t> eager_y(sz(m, 260)), graph_y(sz(m, 260));
        DeviceArray<uint16_t> eager_lo(sz(m, 256)), graph_lo(sz(m, 256));
        DeviceArray<float> eager_t(sz(m, 4)), graph_t(sz(m, 4));
        const dense::SiluQ8Spec spec{256, 4, 0.25f, 2.0f, 0, 1};
        auto run_pair = [&](uint16_t* y_dst, uint16_t* lo_dst, float* t_dst) {
            if (m > dense::k_max_decode_m) {
                dense::gemv_bf16_wide(dxg.get(), m, 8192, wg.desc(), y_dst, ctx.facts, ctx.paths, s);
            } else {
                dense::gemv_bf16(dxg.get(), m, 8192, wg.desc(), y_dst, ctx.facts, ctx.paths, s);
            }
            dense::gemv_silu_q8(dxg.get(), m, 8192, wg.desc(), spec, false, lo_dst, t_dst,
                                ctx.facts, ctx.paths, s);
        };
        run_pair(eager_y.get(), eager_lo.get(), eager_t.get());
        ctx.sync();
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        SEPPIA_TEST_EQ(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal), cudaSuccess);
        run_pair(graph_y.get(), graph_lo.get(), graph_t.get());
        SEPPIA_TEST_EQ(cudaStreamEndCapture(s, &graph), cudaSuccess);
        SEPPIA_TEST_EQ(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), cudaSuccess);
        SEPPIA_TEST_EQ(cudaGraphLaunch(exec, s), cudaSuccess);
        ctx.sync();
        SEPPIA_TEST_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
        SEPPIA_TEST_EQ(cudaGraphDestroy(graph), cudaSuccess);
        const bool same = (eager_y.download() == graph_y.download()) &&
                          (eager_lo.download() == graph_lo.download()) &&
                          (eager_t.download() == graph_t.download());
        std::printf("%s bf16_splitk eager==graph M=%d [260,8192]\n", same ? "PASS" : "FAIL", m);
        ok &= same;
    }
    return ok;
}

}  // namespace

bool test_solo_m8_vs_batch_m20_bit_identity(const GpuContext& ctx, Rng& rng) {
    using F = weights::DenseFormat;
    if (ctx.facts.cc_major < 8) return true;
    constexpr int k_m8 = 8;
    constexpr int k_m20 = 20;
    const Stream s = ctx.stream.get();
    bool ok = true;

    for (int test_sms : {82, 128, 170}) {
        gpu::Facts facts = ctx.facts;
        facts.sms = test_sms;

        {
            const int rows = 2048, cols = 4096;
            DeviceArray<uint16_t> d_x(to_bf16(randn_bf16(rng, sz(k_m20, cols), 0.25)));
            const DenseMat raw = make_dense(rng, rows, cols, F::q8_0, 0.04);
            DeviceArray<uint8_t> d_wt(1);
            const weights::Dense wt = repack_s8tc(ctx, raw, d_wt);
            DeviceArray<uint16_t> d_y8(sz(k_m8, rows)), d_y20(sz(k_m20, rows));
            dense::prepare_q8_1(d_x.get(), k_m20, cols, false, s, 0);
            dense::gemv_bf16_prepared(d_x.get(), k_m8, cols, wt, d_y8.get(), facts, ctx.paths, s, 0);
            dense::gemv_bf16_prepared(d_x.get(), k_m20, cols, wt, d_y20.get(), facts, ctx.paths, s,
                                      0);
            ctx.sync();
            const auto y8 = d_y8.download(), y20 = d_y20.download();
            int mm = 0;
            for (std::size_t i = 0; i < y8.size(); ++i) mm += (y8[i] != y20[i]);
            std::printf("%s bit_id M8==M20 sms=%d o_proj[2048,4096] q8_0: mismatches=%d\n",
                        mm == 0 ? "PASS" : "FAIL", test_sms, mm);
            ok &= (mm == 0);
        }

        {
            const int silu_rows = 256, tail_rows = 4, rows = 260, cols = 8192;
            DeviceArray<uint16_t> d_x(to_bf16(randn_bf16(rng, sz(k_m20, cols), 0.25)));
            const DenseMat raw = make_dense(rng, rows, cols, F::q8_0, 0.04);
            DeviceArray<uint8_t> d_wt(1);
            const weights::Dense wt = repack_s8tc(ctx, raw, d_wt);
            DeviceArray<uint16_t> d_s8(sz(k_m8, silu_rows)), d_s20(sz(k_m20, silu_rows));
            DeviceArray<float> d_t8(sz(k_m8, tail_rows)), d_t20(sz(k_m20, tail_rows));
            dense::SiluQ8Spec sq{silu_rows, tail_rows, 0.25f, 2.0f, 0, 1};
            dense::prepare_q8_1(d_x.get(), k_m20, cols, false, s, 0);
            dense::gemv_silu_q8(d_x.get(), k_m8, cols, wt, sq, true, d_s8.get(), d_t8.get(), facts,
                                ctx.paths, s);
            dense::gemv_silu_q8(d_x.get(), k_m20, cols, wt, sq, true, d_s20.get(), d_t20.get(),
                                facts, ctx.paths, s);
            ctx.sync();
            const auto s8 = d_s8.download(), s20 = d_s20.download();
            const auto t8 = d_t8.download(), t20 = d_t20.download();
            int mm = 0;
            for (std::size_t i = 0; i < s8.size(); ++i) mm += (s8[i] != s20[i]);
            for (std::size_t i = 0; i < t8.size(); ++i) mm += (t8[i] != t20[i]);
            std::printf("%s bit_id M8==M20 sms=%d hc_down[260,8192] q8_0: mismatches=%d\n",
                        mm == 0 ? "PASS" : "FAIL", test_sms, mm);
            ok &= (mm == 0);

            const int gd = 2048;
            const DenseMat raw_up = make_dense(rng, 4 * gd, silu_rows, F::q6_k, 0.04);
            DeviceArray<uint8_t> d_wup(1);
            const weights::Dense wup = repack_s8tc(ctx, raw_up, d_wup);
            DeviceArray<uint16_t> d_xn(to_bf16(randn_bf16(rng, sz(k_m20, 4 * gd), 0.25)));
            DeviceArray<uint16_t> d_m8(sz(k_m8, gd)), d_m20(sz(k_m20, gd));
            dense::GatedMixSpec sp{4, gd, 1, 0, false, nullptr, 0, 0};
            dense::prepare_q8_1(d_s20.get(), k_m20, silu_rows, false, s, 1);
            dense::gemv_gated_mix(d_s20.get(), d_xn.get(), k_m8, silu_rows, wup, sp, true,
                                  d_m8.get(), facts, ctx.paths, s);
            dense::gemv_gated_mix(d_s20.get(), d_xn.get(), k_m20, silu_rows, wup, sp, true,
                                  d_m20.get(), facts, ctx.paths, s);
            ctx.sync();
            const auto m8 = d_m8.download(), m20 = d_m20.download();
            int mm_up = 0;
            for (std::size_t i = 0; i < m8.size(); ++i) mm_up += (m8[i] != m20[i]);
            std::printf("%s bit_id M8==M20 sms=%d hc_up[8192,256] q6_k: mismatches=%d\n",
                        mm_up == 0 ? "PASS" : "FAIL", test_sms, mm_up);
            ok &= (mm_up == 0);
        }

        {
            const int rows = 512, cols = 2048;
            DeviceArray<uint16_t> d_x(to_bf16(randn_bf16(rng, sz(k_m20, cols), 0.25)));
            const DenseMat rg = make_dense(rng, rows, cols, F::q8_0, 0.04);
            const DenseMat ru = make_dense(rng, rows, cols, F::q8_0, 0.04);
            DeviceArray<uint8_t> d_wg(1), d_wu(1);
            const weights::Dense wg = repack_s8tc(ctx, rg, d_wg);
            const weights::Dense wu = repack_s8tc(ctx, ru, d_wu);
            DeviceArray<uint16_t> d_y8(sz(k_m8, rows)), d_y20(sz(k_m20, rows));
            dense::prepare_q8_1(d_x.get(), k_m20, cols, false, s, 0);
            SEPPIA_TEST_CHECK(dense::gemv_swiglu_bf16_prepared(d_x.get(), k_m8, cols, wg, wu,
                                                               d_y8.get(), facts, ctx.paths, s, 0,
                                                               1));
            SEPPIA_TEST_CHECK(dense::gemv_swiglu_bf16_prepared(d_x.get(), k_m20, cols, wg, wu,
                                                               d_y20.get(), facts, ctx.paths, s, 0,
                                                               1));
            ctx.sync();
            const auto y8 = d_y8.download(), y20 = d_y20.download();
            int mm = 0;
            for (std::size_t i = 0; i < y8.size(); ++i) mm += (y8[i] != y20[i]);
            std::printf("%s bit_id M8==M20 sms=%d swiglu[512,2048] q8_0: mismatches=%d\n",
                        mm == 0 ? "PASS" : "FAIL", test_sms, mm);
            ok &= (mm == 0);
        }

        {
            const int hidden = 2048, experts = 256, top_k = 8;
            DeviceArray<uint16_t> d_x(to_bf16(randn_bf16(rng, sz(k_m20, hidden), 0.25)));
            DeviceArray<uint16_t> d_w(to_bf16(randn_bf16(rng, sz(experts, hidden), 0.25)));
            DeviceArray<uint16_t> d_ex(to_bf16(randn_bf16(rng, sz(hidden), 0.25)));
            DeviceArray<int32_t> d_i8(sz(k_m8, top_k)), d_i20(sz(k_m20, top_k));
            DeviceArray<float> d_w8(sz(k_m8, top_k)), d_w20(sz(k_m20, top_k));
            DeviceArray<uint16_t> d_eo8(sz(k_m8)), d_eo20(sz(k_m20));
            DeviceArray<float> d_ws(sz(k_m20, experts));
            DeviceArray<uint32_t> d_cnt(4);
            d_cnt.zero();
            dense::Router r8{};
            r8.x_bf16 = d_x.get();
            r8.w_bf16 = d_w.get();
            r8.extra_row_w_bf16 = d_ex.get();
            r8.extra_row_out_bf16 = d_eo8.get();
            r8.idx = d_i8.get();
            r8.wts = d_w8.get();
            r8.m = k_m8;
            r8.hidden = hidden;
            r8.experts = experts;
            r8.top_k = top_k;
            r8.score = RouterScore::softmax;
            r8.workspace = {d_ws.get(), d_ws.bytes(), d_cnt.get(), d_cnt.bytes()};
            dense::Router r20 = r8;
            r20.m = k_m20;
            r20.idx = d_i20.get();
            r20.wts = d_w20.get();
            r20.extra_row_out_bf16 = d_eo20.get();
            dense::router(r8, facts, ctx.paths, s);
            dense::router(r20, facts, ctx.paths, s);
            ctx.sync();
            const auto i8 = d_i8.download(), i20 = d_i20.download();
            const auto wt8 = d_w8.download(), wt20 = d_w20.download();
            const auto eo8 = d_eo8.download(), eo20 = d_eo20.download();
            int mm = 0;
            for (std::size_t i = 0; i < i8.size(); ++i) mm += (i8[i] != i20[i]);
            for (std::size_t i = 0; i < wt8.size(); ++i) mm += (wt8[i] != wt20[i]);
            for (std::size_t i = 0; i < eo8.size(); ++i) mm += (eo8[i] != eo20[i]);
            std::printf("%s bit_id M8==M20 sms=%d router_256+extra: mismatches=%d\n",
                        mm == 0 ? "PASS" : "FAIL", test_sms, mm);
            ok &= (mm == 0);
        }
    }
    return ok;
}

void run_mx_decode_bench(const GpuContext& ctx) {
    using F = weights::DenseFormat;
    struct ShapeCase {
        const char* name;
        F fmt;
        int rows;
        int cols;
        bool pair;
    };
    const ShapeCase shapes[] = {
        {"NC-latent_dn", F::mxfp8, 768, 3072, false},
        {"NC-latent_up", F::mxfp8, 3072, 768, false},
        {"NC-qkv", F::mxfp8, 4608, 3072, false},
        {"NC-o_proj", F::mxfp8, 3072, 4096, false},
        {"NC-sh_gu", F::mxfp8, 4096, 3072, true},
        {"Q4-gdn_ba", F::mxfp8, 64, 2048, false},
        {"Q4-o_proj", F::mxfp8, 2048, 4096, false},
        {"Q4-sh_gu", F::mxfp8, 512, 2048, true},
        {"Q4-nvfp4-o", F::nvfp4, 2048, 4096, false},
        {"Q4-nvfp4-gu", F::nvfp4, 512, 2048, true},
    };
    const int ms[] = {1, 2, 3, 4, 8};
    Rng rng(0x20261219ULL);
    gpu::Paths paths = ctx.paths;
    paths.dense_m1 = gpu::DenseM1Path::tensor_core;
    cuda::Event ev0 = cuda::Event::create(0);
    cuda::Event ev1 = cuda::Event::create(0);
    const std::size_t target_pool =
        std::max<std::size_t>(160ULL << 20, static_cast<std::size_t>(ctx.facts.l2_bytes) * 3u);

    std::printf("\n=== Cold-L2 MX Decode Graph (sms=%d, L2=%.0f MiB) ===\n", ctx.facts.sms,
                static_cast<double>(ctx.facts.l2_bytes) / (1024.0 * 1024.0));
    std::printf("%-14s | fmt   |  rows x  cols |  M=1   |  M=2   |  M=3   |  M=4   |  M=8   (us)\n",
                "name");

    for (const ShapeCase& sc : shapes) {
        const std::size_t w_bytes_one =
            (sc.fmt == F::nvfp4)
                ? (static_cast<std::size_t>(sc.rows) * (sc.cols / 2))
                : (static_cast<std::size_t>(sc.rows) * sc.cols);
        const std::size_t s_bytes_one =
            (sc.fmt == F::nvfp4)
                ? (static_cast<std::size_t>(sc.rows) * (sc.cols / 16))
                : (static_cast<std::size_t>(sc.rows) * (sc.cols / 32));
        const std::size_t mat_bytes = (w_bytes_one + s_bytes_one) * (sc.pair ? 2u : 1u);
        const int n_rot = std::clamp<int>(static_cast<int>((target_pool + mat_bytes - 1) / mat_bytes),
                                          2, 64);

        DeviceArray<uint8_t> d_wg(static_cast<std::size_t>(n_rot) * w_bytes_one);
        DeviceArray<uint8_t> d_sg(static_cast<std::size_t>(n_rot) * s_bytes_one);
        DeviceArray<uint8_t> d_wu(sc.pair ? static_cast<std::size_t>(n_rot) * w_bytes_one : 16u);
        DeviceArray<uint8_t> d_su(sc.pair ? static_cast<std::size_t>(n_rot) * s_bytes_one : 16u);
        d_wg.poison(0x3C, ctx.stream.get());
        d_sg.poison(0x7F, ctx.stream.get());
        if (sc.pair) {
            d_wu.poison(0x3C, ctx.stream.get());
            d_su.poison(0x7F, ctx.stream.get());
        }

        const auto h_x = randn_bf16(rng, sz(8, sc.cols), 0.5);
        DeviceArray<uint16_t> d_x(to_bf16(h_x));
        DeviceArray<uint16_t> d_y(sz(8, sc.rows));
        const std::size_t ws_b =
            dense::mx_mma_scratch_bytes(sc.rows, sc.cols, 8, ctx.facts, sc.pair);
        DeviceArray<uint8_t> d_ws(std::max<std::size_t>(ws_b, 256u));
        const dense::MxMmaWorkspace mws{ws_b > 0 ? d_ws.get() : nullptr, ws_b};

        double us[5] = {};
        for (int mi = 0; mi < 5; ++mi) {
            const int m = ms[mi];
            cuda::Graph g;
            g.capture(ctx.stream.get(), [&] {
                for (int r = 0; r < n_rot; ++r) {
                    weights::Dense wg{};
                    wg.data = d_wg.get() + static_cast<std::size_t>(r) * w_bytes_one;
                    wg.scales = d_sg.get() + static_cast<std::size_t>(r) * s_bytes_one;
                    wg.rows = sc.rows;
                    wg.cols = sc.cols;
                    wg.format = sc.fmt;
                    wg.global_scale = 1.0f;
                    if (sc.pair) {
                        weights::Dense wu = wg;
                        wu.data = d_wu.get() + static_cast<std::size_t>(r) * w_bytes_one;
                        wu.scales = d_su.get() + static_cast<std::size_t>(r) * s_bytes_one;
                        dense::mx_mma_gate_up_bf16(d_x.get(), m, wg, wu, d_y.get(), ctx.facts,
                                                   paths, ctx.stream.get(), mws);
                    } else {
                        dense::mx_mma_bf16(d_x.get(), m, wg, d_y.get(), ctx.facts, paths,
                                           ctx.stream.get(), mws);
                    }
                }
            });
            g.instantiate(ctx.stream.get());
            for (int w = 0; w < 3; ++w) g.launch(ctx.stream.get());
            constexpr int k_iters = 12;
            ev0.record(ctx.stream.get());
            for (int it = 0; it < k_iters; ++it) g.launch(ctx.stream.get());
            ev1.record(ctx.stream.get());
            cuda::sync_diagnostic(ev1);
            float ms_el = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms_el, ev0.get(), ev1.get()));
            us[mi] = static_cast<double>(ms_el) * 1000.0 / (k_iters * n_rot);
        }
        const auto fn = weights::name_of(sc.fmt);
        std::printf("%-14s | %-5.*s | %5d x %5d | %6.2f | %6.2f | %6.2f | %6.2f | %6.2f\n",
                    sc.name, static_cast<int>(fn.size()), fn.data(), sc.rows, sc.cols, us[0], us[1],
                    us[2], us[3], us[4]);
    }
}

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("kernels_dense_gemv", [] {
        using F = weights::DenseFormat;
        GpuContext ctx;
        if (env_enabled("SEPPIA_GEMV_BENCH")) { run_dense_bench(ctx, false); return; }
        if (env_enabled("SEPPIA_S8TC_BENCH")) { run_dense_bench(ctx, true); return; }
        if (env_enabled("SEPPIA_DENSE_ROOFLINE_MATRIX")) { run_bf16_roofline_matrix(ctx); return; }
        if (env_enabled("SEPPIA_MX_DECODE_BENCH")) { run_mx_decode_bench(ctx); return; }
        if (env_enabled("SEPPIA_DENSE_MX_S8TC_ONLY")) {
            Rng rng_only(20261201);
            SEPPIA_TEST_CHECK(test_s8tc_16x32(ctx, rng_only));
            SEPPIA_TEST_CHECK(test_mx_decode_and_block_formats(ctx, rng_only));
            return;
        }

        Rng rng(20261201);
        bool ok = true;

        for (F fmt : {F::bf16, F::fp8, F::int8, F::int4, F::q4_k, F::q6_k, F::q8_0}) {
            ok &= test_proj(ctx, rng, 1, fmt, false, true);
            ok &= test_proj(ctx, rng, 3, fmt, true, false);
            ok &= test_gemv_any(ctx, rng, 2, 256, k_h, fmt, false);
            ok &= test_dequant_and_quantize(ctx, rng, fmt);
        }
        ok &= test_proj(ctx, rng, 8, F::bf16, false, false);
        ok &= test_proj(ctx, rng, 4, F::int4, false, true, false);
        ok &= test_proj_row_map(ctx, rng, 1, F::int8);
        ok &= test_proj_row_map(ctx, rng, 3, F::q4_k);

        for (F fmt : {F::int4, F::q4_k, F::q6_k, F::q8_0}) ok &= test_gemv_any(ctx, rng, 4, 128, 512, fmt, false);

        const MixCase mix_cases[] = {
            {.nb = 0, .q = 1, .base = true, .write = false, .bf16 = true},
            {.nb = 1, .q = 1, .base = true, .write = true, .abl = edit::AblationKind::plain, .partial = true},
            {.nb = 2, .q = 3, .base = true, .write = true, .abl = edit::AblationKind::gated, .abl_offset = 0.2f, .f32 = true, .partial = true},
            {.nb = 3, .q = 1, .base = false, .write = true, .abl = edit::AblationKind::detected, .det_thresh = 0.1f, .steer_alpha = 0.5f, .partial = true, .side = true},
            {.nb = 5, .q = 4, .base = true, .write = true, .steer_alpha = -0.3f, .f32 = true},
        };
        for (int m : {1, 3}) for (const MixCase& mc : mix_cases) ok &= test_mix(ctx, rng, m, mc);

        ok &= test_gates(ctx, rng, 1, 1, false);
        ok &= test_gates(ctx, rng, 3, 4, true);
        ok &= test_gates(ctx, rng, 3, 8, false);
        for (int m : {1, 2, 3, 8}) {
            ok &= test_router(ctx, rng, m, k_h, seppia::models::inkling2::k_experts,
                              seppia::models::inkling2::k_top_k, false, m == 2, true);
        }

        { Rng fp8_rng(0x587cf8ULL); ok &= test_dequant_fp8_rows(ctx, fp8_rng, F::q8_0, 70, 128); }
        const F dp4a_fmts[] = {F::q8_0, F::q4_k, F::q5_k, F::q6_k, F::iq4_xs};
        for (F fmt : dp4a_fmts) {
            for (int c : {512, 2048}) ok &= test_dequant_fp8_rows(ctx, rng, fmt, 70, c);
        }
        for (F fmt : dp4a_fmts) {
            for (int m : {1, 8}) {
                for (const auto& [r, c] : std::initializer_list<std::pair<int, int>>{
                         {640, 2048}, {512, 2048}, {260, 8192}, {64, 2048}, {256, 1280}, {512, 256}}) {
                    ok &= test_gemv_any(ctx, rng, m, r, c, fmt, false);
                }
                for (const auto& [r, c] : std::initializer_list<std::pair<int, int>>{
                         {260, 8192}, {512, 2048}, {640, 2048}}) {
                    ok &= test_gemv_any(ctx, rng, m, r, c, fmt, true);
                }
            }
            ok &= test_gemv_any(ctx, rng, 1, 1, 2048, fmt, false);
        }
        for (F fmt : {F::bf16, F::fp8, F::int8}) {
            for (int m : {1, 8}) {
                for (const auto& [r, c] : std::initializer_list<std::pair<int, int>>{{256, 2048}, {128, 4096}}) {
                    ok &= test_gemv_any(ctx, rng, m, r, c, fmt, true);
                }
            }
        }

        for (int m : {1, 2, 4, 8}) ok &= test_router(ctx, rng, m, 2048, 256, 8, true, false);
        for (const auto& [h, e, tk, ti] : std::initializer_list<std::tuple<int, int, int, bool>>{
                 {2048, 256, 8, true}, {256, 37, 4, false}, {256, 256, 12, false}, {256, 300, 8, false}}) {
            ok &= test_router(ctx, rng, 2, h, e, tk, true, ti);
        }
        ok &= test_router_softmax_nonfinite(ctx);
        for (int m : {1, 2, 4, 8}) {
            for (bool ex : {false, true}) ok &= test_router(ctx, rng, m, 2048, 256, 8, true, false, false, ex, true);
        }
        ok &= test_router(ctx, rng, 2, 2048, 256, 8, true, true, false, true, true);

        for (int m : {1, 8}) {
            for (const auto& [r, c] : std::initializer_list<std::pair<int, int>>{
                     {256, 256}, {512, 2048}, {260, 8192}, {2048, 512}, {2048, 4096}, {1, 2048}}) {
                ok &= test_q8_split_plane(ctx, rng, m, r, c);
            }
            ok &= test_gemv_bf16_prepared(ctx, rng, m, 2048);
        }
        for (F fmt : dp4a_fmts) {
            for (int m : {1, 8}) ok &= test_gemv_swiglu_bf16_prepared(ctx, rng, m, 512, 2048, fmt, false);
        }
        for (int m : {1, 8}) {
            for (int r : {512, 640}) ok &= test_gemv_swiglu_bf16_prepared(ctx, rng, m, r, 2048, F::q8_0, true);
        }
        for (int m : {1, 2, 3, 4, 8}) {
            ok &= test_gemv_silu_q8(ctx, rng, m, 256, 4, 8192, F::q8_0, true, true);
            ok &= test_gemv_silu_q8(ctx, rng, m, 256, 0, 8192, F::q8_0, true, false);
            ok &= test_gemv_silu_q8(ctx, rng, m, 256, 20, 4096, F::q8_0, true, true);
            ok &= test_gemv_silu_q8(ctx, rng, m, 256, 4, 256, F::q8_0, false, true);
            ok &= test_gemv_gated_mix(ctx, rng, m, 4, 2048, 256, F::q6_k, true, true, true);
            ok &= test_gemv_gated_mix(ctx, rng, m, 4, 2048, 256, F::q8_0, true, true, true, true);
            ok &= test_gemv_gated_mix(ctx, rng, m, 4, 2048, 256, F::q8_0, false, false, false, false);
        }
        for (int m : {1, 8}) {
            ok &= test_gemv_bf16_prepared(ctx, rng, m, 256);
            ok &= test_gemv_any(ctx, rng, m, 256, 10240, F::int8, true, 0.02, 0.5, 1.0 / 32.0);
            ok &= test_gemv_any(ctx, rng, m, 256, 10240, F::bf16, true, 0.02, 0.5, 1.0 / 64.0);
        }

        ok &= test_s8tc_16x32(ctx, rng);
        ok &= test_mx_decode_and_block_formats(ctx, rng);
        ok &= test_pack_bf16_to_q8_0(ctx, rng);
        ok &= test_w8a8_gemm(ctx, rng);
        ok &= test_dequant_int8_rows(ctx, rng);

        Rng q23_rng(20261230);
        for (F fmt : {F::q2_k, F::q3_k}) {
            ok &= test_proj(ctx, q23_rng, 1, fmt, false, true);
            ok &= test_proj(ctx, q23_rng, 3, fmt, true, false);
            ok &= test_gemv_any(ctx, q23_rng, 2, 256, k_h, fmt, false);
            ok &= test_gemv_any(ctx, q23_rng, 4, 128, 512, fmt, false);
            ok &= test_dequant_and_quantize(ctx, q23_rng, fmt);
            for (int c : {512, 2048}) ok &= test_dequant_fp8_rows(ctx, q23_rng, fmt, 70, c);
            for (int m : {1, 4, 8}) {
                for (const auto& [r, c] : std::initializer_list<std::pair<int, int>>{
                         {640, 2048}, {512, 2048}, {260, 8192}, {64, 2048}, {256, 1280}, {512, 256}}) {
                    ok &= test_gemv_any(ctx, q23_rng, m, r, c, fmt, false);
                }
                for (const auto& [r, c] : std::initializer_list<std::pair<int, int>>{
                         {260, 8192}, {512, 2048}, {640, 2048}}) {
                    ok &= test_gemv_any(ctx, q23_rng, m, r, c, fmt, true);
                }
            }
            for (int m : {1, 8}) ok &= test_gemv_swiglu_bf16_prepared(ctx, q23_rng, m, 512, 2048, fmt, false);
            constexpr int k_m = 32, k_n = 256, k_k = 512;
            const DenseMat w = make_dense(q23_rng, k_n, k_k, fmt, 0.04);
            const auto x = randn_bf16(q23_rng, sz(k_m, k_k), 1.0);
            DeviceArray<uint16_t> dx(to_bf16(x)), dy(sz(k_m, k_n));
            DeviceArray<int8_t> d_xi8(sz(k_m, k_k)), d_wi8(sz(k_n, k_k));
            DeviceArray<float> d_xs(sz(k_m)), d_ws(sz(k_n));
            dense::quantize_act_int8(dx.get(), 1, k_m, k_m, k_k, d_xi8.get(), d_xs.get(), ctx.stream.get());
            dense::dequant_int8_rows(w.desc(), d_wi8.get(), d_ws.get(), ctx.stream.get());
            dense::w8a8_gemm({d_xi8.get(), k_k, d_wi8.get(), k_k, d_xs.get(), d_ws.get(),
                              dy.get(), k_n, k_m, k_n, k_k, false},
                             ctx.facts, ctx.stream.get());
            ctx.sync();
            const auto got = bf16_download(dy);
            const auto ref = matvec_ref(w, x, k_m);
            const double l2 = rel_l2(got, ref);
            const bool pass = std::isfinite(l2) && l2 <= 0.015;
            const auto fn = weights::name_of(fmt);
            std::printf("%s prefill w8a8 M=32 %.*s: n=%zu rel_l2=%.5f (bar=0.015)\n",
                        pass ? "PASS" : "FAIL", static_cast<int>(fn.size()), fn.data(),
                        got.size(), l2);
            ok &= pass;
        }

        Rng extra_rng(20261202);
        const F native_fmts[] = {F::bf16, F::int8, F::fp8};
        for (int sms : {82, 128, 188}) {
            const int max_barrier = (sms >= 160) ? 132 : (sms >= 112 ? 68 : 36);
            if (ctx.facts.sms * 2 >= max_barrier) {
                for (int m : {1, 2}) {
                    for (F fmt : native_fmts) {
                        ok &= test_gates(ctx, extra_rng, 1, m, false, sms, fmt);
                        ok &= test_mix_gate_router_fused(ctx, extra_rng, m, 3, sms, fmt);
                    }
                    ok &= test_mix_router_fused(ctx, extra_rng, m, 3, sms);
                }
            }
            for (F fmt : {F::bf16, F::fp8, F::int8}) {
                for (int m : {1, 2, 4, 8}) ok &= test_proj_conv(ctx, extra_rng, m, fmt, sms);
            }
        }
        for (F fmt : {F::int8, F::fp8}) {
            ok &= test_gates(ctx, extra_rng, 3, 2, true, 0, fmt);
            ok &= test_gates(ctx, extra_rng, 3, 2, false, 0, fmt, true);
        }
        for (int m : {4, 8}) {
            ok &= test_mix_router_fused(ctx, extra_rng, m, 2);
            for (F fmt : native_fmts) ok &= test_mix_gate_router_fused(ctx, extra_rng, m, 3, 0, fmt);
        }
        for (int m : {1, 2, 4}) {
            for (F fmt : native_fmts) {
                ok &= test_mix_pair_gates_fused(ctx, extra_rng, m, 2, 1, fmt);
                ok &= test_mix_pair_gates_fused(ctx, extra_rng, m, 3, 3, fmt);
            }
        }

        Rng r2a_rng(20261214);
        for (F fmt : {F::bf16, F::fp8, F::int8}) {
            for (int m : {1, 4, 8}) {
                for (const auto& [r, c] : std::initializer_list<std::pair<int, int>>{
                         {2048, 4096}, {512, 2048}, {2048, 512}, {128, 2048}, {64, 2048}, {260, 8192}}) {
                    ok &= test_gemv_any(ctx, r2a_rng, m, r, c, fmt, true);
                }
            }
            for (int m : {1, 2, 3, 4, 5, 7, 8}) {
                for (const auto& [r, c] : std::initializer_list<std::pair<int, int>>{{512, 2048}, {128, 4096}}) {
                    ok &= test_gemv_swiglu_bf16_prepared(ctx, r2a_rng, m, r, c, fmt, false);
                }
                for (const auto& [tr, c] : std::initializer_list<std::pair<int, int>>{{4, 8192}, {0, 8192}, {4, 512}}) {
                    ok &= test_gemv_silu_q8(ctx, r2a_rng, m, 256, tr, c, fmt, false, false);
                }
                for (bool tap : {true, false}) {
                    ok &= test_gemv_gated_mix(ctx, r2a_rng, m, 4, 2048, 256, fmt, tap, false, false);
                }
            }
        }

        Rng wave_rng(20261215);
        for (int test_sms : {82, 128, 170}) {
            for (int m : {1, 2, 4, 8}) {
                for (bool ex : {false, true}) {
                    ok &= test_router(ctx, wave_rng, m, 2048, 256, 8, true, false, false, ex, true, test_sms);
                }
            }
            ok &= test_router(ctx, wave_rng, 2, 2048, 256, 8, true, true, false, true, true, test_sms);
        }

        Rng batch32_rng(20261216);
        for (int m : {16, 24, 32}) {
            for (bool ex : {false, true}) {
                ok &= test_router(ctx, batch32_rng, m, 2048, 256, 8, true, false, false, ex, false);
            }
            ok &= test_router(ctx, batch32_rng, m, 256, 37, 4, true, false, false, true, false);
            ok &= test_router(ctx, batch32_rng, m, k_h, seppia::models::inkling2::k_experts,
                              seppia::models::inkling2::k_top_k, false, false, true);
            for (F fmt : {F::bf16, F::fp8, F::int8}) {
                ok &= test_gemv_swiglu_bf16_prepared(ctx, batch32_rng, m, 512, 2048, fmt, false);
                ok &= test_gemv_gated_mix(ctx, batch32_rng, m, 4, 2048, 256, fmt, true, false, false);
            }
            ok &= test_gemv_swiglu_bf16_prepared(ctx, batch32_rng, m, 512, 2048, F::q8_0, true);
            ok &= test_gemv_swiglu_bf16_prepared(ctx, batch32_rng, m, 512, 2048, F::q4_k, false);
            ok &= test_mix(ctx, batch32_rng, m, mix_cases[0]);
            ok &= test_mix(ctx, batch32_rng, m, mix_cases[2]);
        }
        ok &= test_bf16_splitk_and_wide(ctx, batch32_rng);
        ok &= test_solo_m8_vs_batch_m20_bit_identity(ctx, batch32_rng);

        {
            const int hc_groups = 4;
            const int hidden = 2048;
            const int hc_dim = hc_groups * hidden;
            const int silu_rows = 256;
            const int tail_rows = 4;
            const DenseMat raw_dn = make_dense(batch32_rng, silu_rows + tail_rows, hc_dim, F::fp8, 0.04);
            const DenseMat raw_up = make_dense(batch32_rng, hc_dim, silu_rows, F::q6_k, 0.04);
            DeviceArray<uint8_t> d_up_s8(1);
            const weights::Dense w_dn = raw_dn.desc();
            const weights::Dense w_up = repack_s8tc(ctx, raw_up, d_up_s8);
            for (int m : {1, 8, 20}) {
                SEPPIA_TEST_CHECK(dense::supports_fp8_a16(w_dn, m));
                SEPPIA_TEST_CHECK(!dense::can_gemv_silu_q8(w_dn, m, silu_rows, tail_rows, true));
                SEPPIA_TEST_CHECK(dense::can_gemv_gated_mix(w_up, m, hc_groups, hidden));
                const std::vector<float> h_xn_f = randn_bf16(batch32_rng, sz(m, hc_dim), 0.25);
                DeviceArray<uint16_t> d_xn(to_bf16(h_xn_f));
                DeviceArray<uint16_t> d_lo(sz(m, silu_rows));
                DeviceArray<float> d_tail(sz(m, tail_rows));
                DeviceArray<uint16_t> d_mix(sz(m, hidden));
                const std::size_t ws_b =
                    dense::fp8_a16_scratch_bytes(w_dn.rows, w_dn.cols, m, ctx.facts);
                DeviceArray<uint8_t> d_ws(std::max<std::size_t>(1, ws_b));
                const dense::Fp8A16Workspace fws{ws_b > 0 ? d_ws.get() : nullptr, ws_b};
                const dense::SiluQ8Spec dspec{silu_rows, tail_rows, 0.25f, 2.0f, 0, 1};
                dense::fp8_a16_silu_tail(d_xn.get(), m, w_dn, dspec, d_lo.get(), d_tail.get(), fws,
                                         ctx.facts, ctx.paths, ctx.stream.get());
                const dense::GatedMixSpec uspec{hc_groups, hidden, 1, 0, true, nullptr, 0, 0};
                dense::gemv_gated_mix(d_lo.get(), d_xn.get(), m, silu_rows, w_up, uspec, false,
                                      d_mix.get(), ctx.facts, ctx.paths, ctx.stream.get());
                ctx.sync();
                const std::vector<float> got_lo = bf16_download(d_lo);
                const std::vector<float> got_tail = d_tail.download();
                const std::vector<float> got_mix = bf16_download(d_mix);
                std::vector<double> ref_lo_d(sz(m, silu_rows)), ref_tail_d(sz(m, tail_rows)),
                    ref_mix_d(sz(m, hidden));
                std::vector<float> ref_lo_f(sz(m, silu_rows));
                for (int i = 0; i < m; ++i) {
                    const float* xrow = &h_xn_f[sz(i, hc_dim)];
                    for (int r = 0; r < silu_rows; ++r) {
                        const double sv = rbf(silu_f64(raw_dn.dot(r, xrow) * dspec.pre_scale));
                        ref_lo_d[sz(i, silu_rows) + sz(r)] = sv;
                        ref_lo_f[sz(i, silu_rows) + sz(r)] = static_cast<float>(sv);
                    }
                    for (int t = 0; t < tail_rows; ++t) {
                        ref_tail_d[sz(i, tail_rows) + sz(t)] =
                            dspec.tail_scale *
                            sigmoid_f64(raw_dn.dot(silu_rows + t, xrow) * dspec.pre_scale);
                    }
                    for (int h = 0; h < hidden; ++h) {
                        double acc = 0.0;
                        for (int g = 0; g < hc_groups; ++g) {
                            const double gw = raw_up.dot(g * hidden + h, &ref_lo_f[sz(i, silu_rows)]);
                            acc += sigmoid_f64(gw) * static_cast<double>(xrow[g * hidden + h]);
                        }
                        ref_mix_d[sz(i, hidden) + sz(h)] = rbf(acc / hc_groups);
                    }
                }
                ok &= check_dp4a_parity("mixed fp8 down lo", got_lo, ref_lo_d);
                ok &= check_dp4a_parity("mixed fp8 down tail", got_tail, ref_tail_d);
                ok &= check_dp4a_parity("mixed fp8 down + q6k up mix", got_mix, ref_mix_d);
            }
        }

        {
            Rng adv_rng(20261217ULL);
            constexpr int k_src_rows = 32;
            constexpr int k_cols = 256;
            const std::vector<int32_t> adv_map = {
                0,
                -1,
                -100000,
                std::numeric_limits<int32_t>::min(),
                k_src_rows,
                k_src_rows + 17,
                std::numeric_limits<int32_t>::max(),
                k_src_rows - 1,
            };
            const int n_out = static_cast<int>(adv_map.size());
            DeviceArray<int32_t> d_map(adv_map);
            for (F fmt : {F::fp8, F::int8, F::bf16, F::int4}) {
                const DenseMat mat = make_dense(adv_rng, k_src_rows, k_cols, fmt, 0.2);
                DeviceArray<uint16_t> d_ref(sz(k_src_rows, k_cols));
                dense::dequant_rows(mat.desc(), d_ref.get(), ctx.stream.get(), k_src_rows);
                weights::Dense gather = mat.desc();
                gather.rows = n_out;
                gather.row_map = d_map.get();
                DeviceArray<uint16_t> d_out(sz(n_out, k_cols));
                CUDA_CHECK(cudaMemsetAsync(d_out.get(), 0xA5, d_out.bytes(), ctx.stream.get()));
                dense::dequant_rows(gather, d_out.get(), ctx.stream.get(), k_src_rows);
                ctx.sync();
                const auto h_ref = d_ref.download();
                const auto h_out = d_out.download();
                for (int r = 0; r < n_out; ++r) {
                    const int32_t idx = adv_map[static_cast<std::size_t>(r)];
                    const bool valid = idx >= 0 && idx < k_src_rows;
                    for (int c = 0; c < k_cols; ++c) {
                        const uint16_t got_u = h_out[sz(r, k_cols) + sz(c)];
                        const uint16_t exp_u =
                            valid ? h_ref[sz(idx, k_cols) + sz(c)] : static_cast<uint16_t>(0u);
                        SEPPIA_TEST_EQ(got_u, exp_u);
                    }
                }
            }
            std::printf("PASS dequant_rows adversarial OOB/negative guard (fp8/int8/bf16/int4)\n");
        }

        {
            Rng embed_rng(20261218ULL);
            constexpr int vocab_rows = 32;
            const std::vector<int64_t> bad_tokens = {
                0,
                -1,
                -999999LL,
                std::numeric_limits<int64_t>::min(),
                vocab_rows,
                0x7FFFFFFFLL,
                (1LL << 32),
                vocab_rows - 1,
            };
            const int n_toks = static_cast<int>(bad_tokens.size());
            DeviceArray<int64_t> d_toks(bad_tokens);

            for (int hidden_dim : {k_h, 2048}) {
                const DenseMat mat_bf16 = make_dense(embed_rng, vocab_rows, hidden_dim, F::bf16, 0.25);
                const std::vector<float> norm_w(sz(hidden_dim), 1.0f);
                DeviceArray<float> d_norm_w(norm_w);
                DeviceArray<float> d_out(sz(n_toks, hidden_dim));
                CUDA_CHECK(cudaMemsetAsync(d_out.get(), 0xA5, d_out.bytes(), ctx.stream.get()));
                dense::embed(d_toks.get(), n_toks, mat_bf16.desc(), d_norm_w.get(), d_out.get(),
                             ctx.paths, ctx.stream.get());
                ctx.sync();
                const auto h_out = d_out.download();
                for (int r = 0; r < n_toks; ++r) {
                    const int64_t tid = bad_tokens[static_cast<std::size_t>(r)];
                    const bool valid = tid >= 0 && tid < vocab_rows;
                    if (!valid) {
                        for (int c = 0; c < hidden_dim; ++c) {
                            SEPPIA_TEST_EQ(h_out[sz(r, hidden_dim) + sz(c)], 0.0f);
                        }
                    } else {
                        bool any_nonzero = false;
                        for (int c = 0; c < hidden_dim; ++c) {
                            const float v = h_out[sz(r, hidden_dim) + sz(c)];
                            SEPPIA_TEST_CHECK(std::isfinite(v));
                            if (v != 0.0f) any_nonzero = true;
                        }
                        SEPPIA_TEST_CHECK(any_nonzero);
                    }
                }
            }

            {
                const DenseMat mat_i8 = make_dense(embed_rng, vocab_rows, k_h, F::int8, 0.25);
                const std::vector<float> norm_w(sz(k_h), 1.0f);
                DeviceArray<float> d_norm_w(norm_w);
                DeviceArray<float> d_out(sz(n_toks, k_h));
                CUDA_CHECK(cudaMemsetAsync(d_out.get(), 0xA5, d_out.bytes(), ctx.stream.get()));
                dense::embed(d_toks.get(), n_toks, mat_i8.desc(), d_norm_w.get(), d_out.get(),
                             ctx.paths, ctx.stream.get());
                ctx.sync();
                const auto h_out = d_out.download();
                for (int r = 0; r < n_toks; ++r) {
                    const int64_t tid = bad_tokens[static_cast<std::size_t>(r)];
                    const bool valid = tid >= 0 && tid < vocab_rows;
                    if (!valid) {
                        for (int c = 0; c < k_h; ++c) {
                            SEPPIA_TEST_EQ(h_out[sz(r, k_h) + sz(c)], 0.0f);
                        }
                    } else {
                        bool any_nonzero = false;
                        for (int c = 0; c < k_h; ++c) {
                            const float v = h_out[sz(r, k_h) + sz(c)];
                            SEPPIA_TEST_CHECK(std::isfinite(v));
                            if (v != 0.0f) any_nonzero = true;
                        }
                        SEPPIA_TEST_CHECK(any_nonzero);
                    }
                }
            }
            std::printf("PASS dense::embed adversarial OOB/negative guard (bf16_2304/bf16_generic/int8)\n");
        }

        {
            for (int cols : {256, 2048, 9216}) {
                constexpr int rows = 4;
                std::vector<uint16_t> h_x(sz(rows, cols), 0u);
                h_x[sz(0, cols) + 0] = 0x0001u;
                h_x[sz(0, cols) + 1] = 0x8001u;
                h_x[sz(1, cols) + 3] = 0x0002u;
                h_x[sz(2, cols) + 7] = 0x3F80u;
                DeviceArray<uint16_t> d_x(h_x);
                DeviceArray<uint8_t> d_fp8(sz(rows, cols));
                DeviceArray<float> d_scales(rows);
                dense::quantize_act_fp8(d_x.get(), rows, cols, d_fp8.get(), d_scales.get(),
                                        ctx.stream.get());
                ctx.sync();
                const auto h_fp8 = d_fp8.download();
                const auto h_scales = d_scales.download();
                for (int r = 0; r < rows; ++r) {
                    SEPPIA_TEST_CHECK(std::isfinite(h_scales[static_cast<std::size_t>(r)]));
                    if (r == 0 || r == 1 || r == 3) {
                        SEPPIA_TEST_EQ(h_scales[static_cast<std::size_t>(r)], 0.0f);
                    }
                    for (int c = 0; c < cols; ++c) {
                        const uint8_t q = h_fp8[sz(r, cols) + sz(c)];
                        SEPPIA_TEST_CHECK((q & 0x7Fu) != 0x7Fu);
                    }
                }
            }
            std::printf("PASS quantize_act_fp8 BF16 subnormal guard (cols=256/2048/9216, 0 E4M3 NaN)\n");
        }

        {
            constexpr int rows = 67;
            constexpr int rows_pad = 80;
            constexpr int cols = 256;
            constexpr int n_blks = cols / 32;
            constexpr int k_sf_tiles = (n_blks + 3) / 4;
            const std::size_t swz_bytes = dense::mxfp8_swizzled_scale_bytes(rows_pad, cols);
            std::vector<float> h_f = randn_bf16(rng, sz(rows, cols), 0.75);
            h_f[0] = std::numeric_limits<float>::quiet_NaN();
            h_f[1] = std::numeric_limits<float>::infinity();
            for (int c = 0; c < 32; ++c) h_f[sz(3, cols) + sz(c)] = 0.0f;
            DeviceArray<uint16_t> d_x(to_bf16(h_f));
            DeviceArray<uint8_t> d_fp8(sz(rows_pad, cols));
            DeviceArray<uint8_t> d_lin(sz(rows_pad, n_blks));
            DeviceArray<uint8_t> d_swz(swz_bytes);
            CUDA_CHECK(cudaMemsetAsync(d_fp8.get(), 0xA5, d_fp8.bytes(), ctx.stream.get()));
            CUDA_CHECK(cudaMemsetAsync(d_lin.get(), 0xA5, d_lin.bytes(), ctx.stream.get()));
            CUDA_CHECK(cudaMemsetAsync(d_swz.get(), 0xA5, d_swz.bytes(), ctx.stream.get()));
            dense::quantize_mxfp8_rows(d_x.get(), rows, rows_pad, cols, d_fp8.get(), d_lin.get(),
                                       d_swz.get(), ctx.stream.get());
            ctx.sync();
            const auto h_fp8 = d_fp8.download();
            const auto h_lin = d_lin.download();
            const auto h_swz = d_swz.download();
            auto swz_idx = [](int r, int kb) -> std::size_t {
                const int r_tile = r >> 7;
                const int r_in = r & 127;
                const int k_tile = kb >> 2;
                const int k_in = kb & 3;
                return (static_cast<std::size_t>(r_tile) * k_sf_tiles +
                        static_cast<std::size_t>(k_tile)) *
                           512u +
                       static_cast<std::size_t>((r_in & 31) * 16 + (r_in >> 5) * 4 + k_in);
            };
            for (int r = 0; r < rows_pad; ++r) {
                for (int kb = 0; kb < n_blks; ++kb) {
                    const uint8_t lin_u = h_lin[sz(r, n_blks) + sz(kb)];
                    const uint8_t swz_u = h_swz[swz_idx(r, kb)];
                    SEPPIA_TEST_EQ(lin_u, swz_u);
                    if (r >= rows) {
                        SEPPIA_TEST_EQ(lin_u, static_cast<uint8_t>(0x7Fu));
                        for (int i = 0; i < 32; ++i) {
                            SEPPIA_TEST_EQ(h_fp8[sz(r, cols) + sz(kb * 32 + i)],
                                           static_cast<uint8_t>(0u));
                        }
                    } else if (r == 3 && kb == 0) {
                        SEPPIA_TEST_EQ(lin_u, static_cast<uint8_t>(0x7Fu));
                    } else {
                        for (int i = 0; i < 32; ++i) {
                            SEPPIA_TEST_CHECK((h_fp8[sz(r, cols) + sz(kb * 32 + i)] & 0x7Fu) !=
                                              0x7Fu);
                        }
                    }
                }
            }
            const bool has_mx = seppia::kernels::blas::supports_mxfp8_gemm();
            SEPPIA_TEST_EQ(cudaGetLastError(), cudaSuccess);
            if (ctx.facts.cc() < 120) {
                SEPPIA_TEST_CHECK(!has_mx);
            } else if (has_mx) {
                constexpr int n = 128, k = 256;
                constexpr int nb = k / 32;
                const std::vector<float> hw = randn_bf16(rng, sz(n, k), 0.5);
                DeviceArray<uint16_t> dw(to_bf16(hw));
                DeviceArray<uint8_t> dqw(sz(n, k)), dlw(sz(n, nb));
                DeviceArray<uint8_t> dsw(dense::mxfp8_swizzled_scale_bytes(n, k));
                dense::quantize_mxfp8_rows(dw.get(), n, n, k, dqw.get(), dlw.get(), dsw.get(),
                                           ctx.stream.get());
                ctx.sync();
                DeviceArray<uint8_t> dws(std::size_t{4} << 20);
                const auto hqw = dqw.download();
                const auto hlw = dlw.download();
                for (const int m : {16, 32, 48, 64}) {
                    const std::vector<float> hx = randn_bf16(rng, sz(m, k), 0.5);
                    DeviceArray<uint16_t> dx(to_bf16(hx));
                    DeviceArray<uint8_t> dqx(sz(m, k)), dlx(sz(m, nb));
                    DeviceArray<uint8_t> dsx(dense::mxfp8_swizzled_scale_bytes(m, k));
                    dense::quantize_mxfp8_rows(dx.get(), m, m, k, dqx.get(), dlx.get(), dsx.get(),
                                               ctx.stream.get());
                    DeviceArray<uint16_t> dy(sz(m, n));
                    SEPPIA_TEST_CHECK(seppia::kernels::blas::mxfp8_gemm(
                        dqx.get(), dsx.get(), k, dqw.get(), dsw.get(), k, dy.get(), n, m, n, k,
                        dws.get(), dws.bytes(), ctx.stream.get()));
                    ctx.sync();
                    const auto got = bf16_download(dy);
                    const auto hqx = dqx.download();
                    const auto hlx = dlx.download();
                    std::vector<double> ref(sz(m, n), 0.0), rnd(sz(m, n), 0.0);
                    for (int r = 0; r < m; ++r) {
                        for (int c = 0; c < n; ++c) {
                            double acc = 0.0;
                            for (int kb = 0; kb < nb; ++kb) {
                                const double sx =
                                    std::ldexp(1.0, static_cast<int>(hlx[sz(r, nb) + sz(kb)]) - 127);
                                const double sw =
                                    std::ldexp(1.0, static_cast<int>(hlw[sz(c, nb) + sz(kb)]) - 127);
                                double bsum = 0.0;
                                for (int i = 0; i < 32; ++i) {
                                    const int kk = kb * 32 + i;
                                    bsum +=
                                        static_cast<double>(fp8_e4m3_to_f32(hqx[sz(r, k) + sz(kk)])) *
                                        static_cast<double>(fp8_e4m3_to_f32(hqw[sz(c, k) + sz(kk)]));
                                }
                                acc += bsum * sx * sw;
                            }
                            ref[sz(r, n) + sz(c)] = acc;
                            rnd[sz(r, n) + sz(c)] = rbf(acc);
                        }
                    }
                    const std::string tag = "blas::mxfp8_gemm " + std::to_string(m) + "x128x256";
                    ok &= OracleCheck{tag.c_str(), 1.0 / 64.0, 2e-4, 0.01}(got, ref, &rnd);
                }
            }
            std::printf("PASS quantize_mxfp8_rows + blas::mxfp8_gemm (supports_mxfp8=%d)\n",
                        has_mx ? 1 : 0);
        }

        {
            const Stream s = ctx.stream.get();
            for (int cols : {1, 7, 13, 65, 257}) {
                const int rows = 11;
                const int src_ld = cols + 9;
                const int dst_ld = cols + 5;
                std::vector<uint16_t> src(sz(rows, src_ld), f32_to_bf16(99.0f));
                std::vector<float> rs(rows), cs(cols);
                for (int r = 0; r < rows; ++r) {
                    rs[r] = (r == 0) ? 0.0f : (r == 1 ? 1e-40f : static_cast<float>(0.5 * rng.normal()));
                    for (int c = 0; c < cols; ++c) {
                        src[sz(r, src_ld) + c] = f32_to_bf16(static_cast<float>(0.5 * rng.normal()));
                    }
                }
                for (int c = 0; c < cols; ++c) {
                    cs[c] = (c == 0) ? 0.0f : static_cast<float>(0.5 * rng.normal());
                }
                DeviceArray<uint16_t> d_src(src);
                DeviceArray<uint16_t> d_dst(std::vector<uint16_t>(sz(rows, dst_ld), f32_to_bf16(-7.0f)));
                DeviceArray<float> d_rs(rs), d_cs(cs);
                dense::scale_bf16_unpad(d_src.get(), src_ld, d_dst.get(), dst_ld, d_rs.get(),
                                        d_cs.get(), rows, cols, s);
                dense::scale_bf16_unpad(d_src.get(), src_ld, d_src.get(), src_ld, d_rs.get(),
                                        d_cs.get(), rows, cols, s);
                ctx.sync();
                const auto got_oo = d_dst.download();
                const auto got_ip = d_src.download();
                std::vector<float> got_f(sz(rows, cols)), got_ip_f(sz(rows, cols));
                std::vector<double> ref(sz(rows, cols)), rnd(sz(rows, cols));
                for (int r = 0; r < rows; ++r) {
                    for (int c = 0; c < cols; ++c) {
                        const std::size_t idx = sz(r, cols) + c;
                        got_f[idx] = bf16_to_f32(got_oo[sz(r, dst_ld) + c]);
                        got_ip_f[idx] = bf16_to_f32(got_ip[sz(r, src_ld) + c]);
                        const double v = static_cast<double>(bf16_to_f32(src[sz(r, src_ld) + c])) *
                                         rs[r] * cs[c];
                        ref[idx] = v;
                        rnd[idx] = rbf(v);
                    }
                }
                ok &= OracleCheck{"scale_bf16_unpad oop", 1e-2, 1e-5, 0.0}(got_f, ref, &rnd);
                ok &= OracleCheck{"scale_bf16_unpad ip", 1e-2, 1e-5, 0.0}(got_ip_f, ref, &rnd);
            }

            auto pack_split_q8 = [&](const DenseMat& mat, DeviceArray<uint8_t>& d_q,
                                     DeviceArray<uint16_t>& d_sc) -> weights::Dense {
                const int nb = mat.cols / 32;
                std::vector<uint8_t> q(sz(mat.rows, mat.cols));
                std::vector<uint16_t> sc(sz(mat.rows, nb));
                for (int r = 0; r < mat.rows; ++r) {
                    for (int b = 0; b < nb; ++b) {
                        const uint8_t* blk =
                            mat.raw_host.data() + (sz(r, nb) + sz(b)) * std::size_t{34};
                        std::memcpy(&sc[sz(r, nb) + sz(b)], blk, 2);
                        std::memcpy(&q[sz(r, mat.cols) + sz(b) * 32u], blk + 2, 32);
                    }
                }
                d_q = DeviceArray<uint8_t>(q);
                d_sc = DeviceArray<uint16_t>(sc);
                weights::Dense w = mat.desc();
                w.data = d_q.get();
                w.scales = d_sc.get();
                return w;
            };

            for (const auto& [groups, silu_rows, group_dim] :
                 std::array<std::tuple<int, int, int>, 2>{{{2, 128, 256}, {4, 256, 256}}}) {
                const int in_cols = groups * group_dim;
                const int tail_rows = groups * (groups + 1);
                const int down_rows = silu_rows + tail_rows;
                const DenseMat raw_dn = make_dense(rng, down_rows, in_cols, F::q8_0, 0.03);
                const DenseMat raw_up = make_dense(rng, in_cols, silu_rows, F::q8_0, 0.03);
                DeviceArray<uint8_t> dq_dn, dq_up;
                DeviceArray<uint16_t> ds_dn, ds_up;
                const weights::Dense w_dn = pack_split_q8(raw_dn, dq_dn, ds_dn);
                const weights::Dense w_up = pack_split_q8(raw_up, dq_up, ds_up);

                SEPPIA_TEST_CHECK(!dense::supports_small_gemm_gated_mix(
                    raw_dn.desc(), w_up, 16, silu_rows, tail_rows, groups, group_dim));

                for (int m : {9, 16, 32, 33, 48, 64}) {
                    SEPPIA_TEST_CHECK(dense::supports_small_gemm_gated_mix(
                        w_dn, w_up, m, silu_rows, tail_rows, groups, group_dim));
                    const std::vector<float> xn = randn_bf16(rng, sz(m, in_cols), 0.5);
                    DeviceArray<uint16_t> dxn(to_bf16(xn)), out_d(sz(m, group_dim));
                    DeviceArray<uint16_t> tap_d(sz(m, group_dim * 2));
                    DeviceArray<float> tail_d(sz(m, tail_rows));
                    const std::size_t ws_b =
                        dense::small_gemm_gated_mix_scratch_bytes(m, in_cols, down_rows, silu_rows);
                    DeviceArray<uint8_t> ws(ws_b);
                    dense::small_gemm_gated_mix(
                        dxn.get(), m, in_cols, w_dn, w_up, silu_rows, tail_rows, groups, group_dim,
                        1.0f / static_cast<float>(groups), 2.0f, tail_d.get(), out_d.get(),
                        tap_d.get(), static_cast<std::size_t>(group_dim * 2),
                        static_cast<std::size_t>(group_dim), ws.get(), ws_b, ctx.facts, ctx.paths,
                        s, -1);
                    ctx.sync();
                    std::vector<double> ref_t(sz(m, tail_rows)), ref_o(sz(m, group_dim));
                    for (int mi = 0; mi < m; ++mi) {
                        std::vector<float> silu(silu_rows);
                        for (int r = 0; r < silu_rows; ++r) {
                            silu[sz(r)] = static_cast<float>(
                                silu_f64(raw_dn.dot(r, &xn[sz(mi, in_cols)]) / groups));
                        }
                        for (int r = 0; r < tail_rows; ++r) {
                            ref_t[sz(mi, tail_rows) + r] =
                                2.0 * sigmoid_f64(raw_dn.dot(silu_rows + r, &xn[sz(mi, in_cols)]) /
                                                  groups);
                        }
                        for (int d = 0; d < group_dim; ++d) {
                            double acc = 0.0;
                            for (int g = 0; g < groups; ++g) {
                                acc += sigmoid_f64(raw_up.dot(g * group_dim + d, silu.data())) *
                                       xn[sz(mi, in_cols) + sz(g * group_dim + d)];
                            }
                            ref_o[sz(mi, group_dim) + d] = acc / groups;
                        }
                    }
                    ok &= check_dp4a_parity("q8_0 small_gemm_gated_mix tail", tail_d.download(), ref_t);
                    const auto got_o = bf16_download(out_d);
                    ok &= check_rel_l2("q8_0 small_gemm_gated_mix out", got_o, ref_o, 1.5e-2);
                    const auto got_tap = bf16_download(tap_d);
                    for (int mi = 0; mi < m; ++mi) {
                        for (int d = 0; d < group_dim; ++d) {
                            SEPPIA_TEST_EQ(got_tap[sz(mi, group_dim * 2) + group_dim + d],
                                           got_o[sz(mi, group_dim) + d]);
                        }
                    }
                    if (m == 33) {
                        SEPPIA_TEST_THROWS(
                            dense::small_gemm_gated_mix(
                                dxn.get(), m, in_cols, w_dn, w_up, silu_rows, tail_rows, groups,
                                group_dim, 0.25f, 2.0f, tail_d.get(), out_d.get(), nullptr, 0, 0,
                                ws.get(), ws_b, ctx.facts, ctx.paths, s, 0),
                            std::runtime_error);
                    }
                }
            }
            {
                const int m = 64, cols = 2048, silu_rows = 256, tail_rows = 20, gdim = 512;
                const DenseMat raw_dn = make_dense(rng, silu_rows + tail_rows, cols, F::q4_k, 0.03);
                const DenseMat raw_up = make_dense(rng, cols, silu_rows, F::q4_k, 0.03);
                DeviceArray<uint8_t> t_dn, t_up;
                const weights::Dense w_dn = repack_s8tc(ctx, raw_dn, t_dn);
                const weights::Dense w_up = repack_s8tc(ctx, raw_up, t_up);
                SEPPIA_TEST_CHECK(dense::supports_small_gemm_gated_mix(
                    w_dn, w_up, m, silu_rows, tail_rows, 4, gdim));
                const std::vector<float> xn = randn_bf16(rng, sz(m, cols), 0.5);
                DeviceArray<uint16_t> dxn(to_bf16(xn)), out_d(sz(m, gdim));
                DeviceArray<float> tail_d(sz(m, tail_rows));
                const std::size_t ws_b =
                    dense::small_gemm_gated_mix_scratch_bytes(m, cols, silu_rows + tail_rows, silu_rows);
                DeviceArray<uint8_t> ws(ws_b);
                dense::small_gemm_gated_mix(dxn.get(), m, cols, w_dn, w_up, silu_rows, tail_rows, 4,
                                            gdim, 0.25f, 2.0f, tail_d.get(), out_d.get(), nullptr, 0,
                                            0, ws.get(), ws_b, ctx.facts, ctx.paths, s, -1);
                ctx.sync();
                std::vector<double> ref_o(sz(m, gdim));
                for (int mi = 0; mi < m; ++mi) {
                    std::vector<float> silu(silu_rows);
                    for (int r = 0; r < silu_rows; ++r) {
                        silu[sz(r)] = static_cast<float>(silu_f64(raw_dn.dot(r, &xn[sz(mi, cols)]) * 0.25));
                    }
                    for (int d = 0; d < gdim; ++d) {
                        double acc = 0.0;
                        for (int g = 0; g < 4; ++g) {
                            acc += sigmoid_f64(raw_up.dot(g * gdim + d, silu.data())) *
                                   xn[sz(mi, cols) + sz(g * gdim + d)];
                        }
                        ref_o[sz(mi, gdim) + d] = acc * 0.25;
                    }
                }
                ok &= check_rel_l2("s8tc small_gemm_gated_mix M=64 out", bf16_download(out_d),
                                   ref_o, 2.0e-2);
            }
            std::printf("PASS test_scale_bf16_unpad_and_small_gemm_gated_mix\n");
        }

        SEPPIA_TEST_CHECK(ok);
    });
}
