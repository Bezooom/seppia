#include "l0_quant_helpers.h"

#include "core/arena.h"
#include "core/perf.h"
#include "kernels/dense/dense.h"
#include "kernels/moe/moe.h"
#include "nn/head.h"
#include "nn/linear.h"
#include "nn/mlp.h"
#include "nn/moe.h"
#include "seppia/gpu_facts.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;

float bf16_round(float v) { return bf16_to_f32(f32_to_bf16(v)); }

std::vector<float> from_bf16(const std::vector<uint16_t>& v) {
    std::vector<float> out(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) out[i] = bf16_to_f32(v[i]);
    return out;
}

struct MxDenseHolder {
    int rows = 0;
    int cols = 0;
    weights::DenseFormat fmt = weights::DenseFormat::mxfp8;
    float global_scale = 1.0f;
    std::vector<double> ref_vals;
    std::optional<DeviceArray<uint8_t>> data;
    std::optional<DeviceArray<uint8_t>> scales;

    weights::Dense desc() const {
        weights::Dense w{};
        w.data = data->get();
        w.scales = scales ? scales->get() : nullptr;
        w.rows = rows;
        w.cols = cols;
        w.format = fmt;
        w.global_scale = global_scale;
        return w;
    }
};

MxDenseHolder make_mx_dense(Rng& rng, int rows, int cols, weights::DenseFormat fmt) {
    MxDenseHolder h{};
    h.rows = rows;
    h.cols = cols;
    h.fmt = fmt;
    h.ref_vals.resize(sz(rows, cols));
    if (fmt == weights::DenseFormat::mxfp8 || fmt == weights::DenseFormat::mxfp8_block32) {
        const bool blk32 = (fmt == weights::DenseFormat::mxfp8_block32);
        const int sc_rows = blk32 ? ((rows + 31) / 32) : rows;
        const int sc_cols = (cols + 31) / 32;
        std::vector<uint8_t> codes(sz(rows, cols));
        std::vector<uint8_t> sc(sz(sc_rows, sc_cols));
        for (int sr = 0; sr < sc_rows; ++sr) {
            for (int sc_c = 0; sc_c < sc_cols; ++sc_c) {
                sc[sz(sr, sc_cols) + sz(sc_c)] = static_cast<uint8_t>(124 + (rng.next() % 5));
            }
        }
        for (int r = 0; r < rows; ++r) {
            const int sr = blk32 ? (r >> 5) : r;
            for (int c = 0; c < cols; ++c) {
                const uint8_t code = f32_to_e4m3(static_cast<float>(rng.normal() * 1.5));
                codes[sz(r, cols) + sz(c)] = code;
                const float s = ue8m0_to_f32(sc[sz(sr, sc_cols) + sz(c >> 5)]);
                h.ref_vals[sz(r, cols) + sz(c)] =
                    static_cast<double>(fp8_e4m3_to_f32(code)) * static_cast<double>(s);
            }
        }
        h.data.emplace(codes);
        h.scales.emplace(sc);
    } else if (fmt == weights::DenseFormat::fp8_block) {
        const int sc_rows = (rows + 127) / 128;
        const int sc_cols = (cols + 127) / 128;
        std::vector<uint8_t> codes(sz(rows, cols));
        std::vector<float> sc(sz(sc_rows, sc_cols));
        for (float& v : sc) v = static_cast<float>(rng.uniform(0.05, 0.25));
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                const uint8_t code = f32_to_e4m3(static_cast<float>(rng.normal() * 1.5));
                codes[sz(r, cols) + sz(c)] = code;
                const float s = sc[sz(r >> 7, sc_cols) + sz(c >> 7)];
                h.ref_vals[sz(r, cols) + sz(c)] =
                    static_cast<double>(fp8_e4m3_to_f32(code)) * static_cast<double>(s);
            }
        }
        h.data.emplace(codes);
        h.scales.emplace(as_bytes_vec(sc));
    } else {
        h.global_scale = 0.25f;
        const int sc_cols = cols / 16;
        std::vector<uint8_t> codes(sz(rows, cols / 2));
        std::vector<uint8_t> sc(sz(rows, sc_cols));
        for (int r = 0; r < rows; ++r) {
            for (int sb = 0; sb < sc_cols; ++sb) {
                const uint8_t s_byte = f32_to_e4m3(static_cast<float>(rng.uniform(0.25, 2.0))) & 0x7Fu;
                sc[sz(r, sc_cols) + sz(sb)] = s_byte;
                const double s = static_cast<double>(fp8_e4m3_to_f32(s_byte)) *
                                 static_cast<double>(h.global_scale) * 0.5;
                for (int j = 0; j < 8; ++j) {
                    const uint8_t lo = static_cast<uint8_t>(rng.next() & 0xFu);
                    const uint8_t hi = static_cast<uint8_t>(rng.next() & 0xFu);
                    codes[sz(r, cols / 2) + sz(sb * 8 + j)] = static_cast<uint8_t>(lo | (hi << 4));
                    h.ref_vals[sz(r, cols) + sz(sb * 16 + 2 * j + 0)] =
                        static_cast<double>(kernels::mxfp4_value(lo)) * s;
                    h.ref_vals[sz(r, cols) + sz(sb * 16 + 2 * j + 1)] =
                        static_cast<double>(kernels::mxfp4_value(hi)) * s;
                }
            }
        }
        h.data.emplace(codes);
        h.scales.emplace(sc);
    }
    return h;
}

std::vector<double> matmul_ref_f64(const std::vector<float>& x, int m, int k,
                                   const std::vector<double>& w, int n) {
    std::vector<double> out(sz(m, n), 0.0);
    for (int mi = 0; mi < m; ++mi) {
        for (int r = 0; r < n; ++r) {
            double s = 0.0;
            for (int c = 0; c < k; ++c) {
                s += static_cast<double>(x[sz(mi, k) + sz(c)]) * w[sz(r, k) + sz(c)];
            }
            out[sz(mi, n) + sz(r)] = s;
        }
    }
    return out;
}

double swiglu_ref_f64(double gate, double up, bool softcap) {
    const double g = static_cast<double>(bf16_round(static_cast<float>(gate)));
    const double u = static_cast<double>(bf16_round(static_cast<float>(up)));
    const double sig = 1.0 / (1.0 + std::exp(-g));
    if (softcap) return (std::tanh(g * 0.25) * 4.0 * sig) * (std::tanh(u * 0.04) * 25.0);
    return (g * sig) * u;
}

void test_dense_gguf_and_s8tc(Rng& rng, const gpu::Facts& facts, const gpu::Paths& paths,
                              Stream stream, bool fast) {
    using F = weights::DenseFormat;
    const std::vector<F> fmts = {
        F::q4_1, F::q5_1, F::q2_0, F::iq1_s, F::iq1_m, F::iq2_xxs, F::iq2_xs, F::iq2_s,
        F::iq3_xxs, F::iq3_s, F::mxfp4, F::q2_k, F::q3_k,
    };
    const int rows = fast ? 32 : 64;
    const int cols = fast ? 256 : 512;

    for (F fmt : fmts) {
        const DenseMat dm = make_dense(rng, rows, cols, fmt, 0.2);
        const weights::Dense w = dm.desc();

        DeviceArray<uint16_t> dq_dev(sz(rows, cols));
        kernels::dense::dequant_rows(w, dq_dev.get(), stream);
        cuda::sync_download(stream);
        const auto dq_f = from_bf16(download_vec<uint16_t>(dq_dev.get(), sz(rows, cols)));
        SEPPIA_TEST_CHECK(check_rel_l2(("dequant_" + std::string(weights::name_of(fmt))).c_str(),
                                       dq_f, dm.ref_vals, 5e-3));

        DeviceArray<int8_t> i8_dev(sz(rows, cols));
        DeviceArray<float> i8_sc_dev(sz(rows));
        kernels::dense::dequant_int8_rows(w, i8_dev.get(), i8_sc_dev.get(), stream);
        cuda::sync_download(stream);
        const auto i8_h = download_vec<int8_t>(i8_dev.get(), sz(rows, cols));
        const auto sc_h = download_vec<float>(i8_sc_dev.get(), sz(rows));
        std::vector<float> i8_f(sz(rows, cols));
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                i8_f[sz(r, cols) + sz(c)] = static_cast<float>(i8_h[sz(r, cols) + sz(c)]) * sc_h[sz(r)];
            }
        }
        SEPPIA_TEST_CHECK(check_rel_l2(("dequant_i8_" + std::string(weights::name_of(fmt))).c_str(),
                                       i8_f, dm.ref_vals, 2e-2));

        for (int m : {1, 4}) {
            const auto x_f = randn_bf16(rng, sz(m, cols), 0.5);
            DeviceArray<uint16_t> x_dev(to_bf16(x_f));
            DeviceArray<float> y_dev(sz(m, rows));
            kernels::dense::gemv(x_dev.get(), m, cols, w, y_dev.get(), facts, paths, stream);
            cuda::sync_download(stream);
            const auto got = download_vec<float>(y_dev.get(), sz(m, rows));
            const auto ref = matmul_ref_f64(x_f, m, cols, dm.ref_vals, rows);
            SEPPIA_TEST_CHECK(
                check_dp4a_parity(("gemv_" + std::string(weights::name_of(fmt))).c_str(), got, ref));
        }

        if (fmt == F::iq3_xxs || fmt == F::iq3_s) {
            const std::size_t sb = kernels::dense::s8tc_matrix_bytes(fmt, rows, cols);
            SEPPIA_TEST_CHECK(sb > 0);
            DeviceArray<uint8_t> s8_dev(sb);
            kernels::dense::repack_to_s8tc(w.data, fmt, rows, cols, s8_dev.get(), stream);
            weights::Dense ws = w;
            ws.data = s8_dev.get();
            ws.layout = weights::DenseLayout::s8tc_16x32;
            kernels::dense::dequant_rows(ws, dq_dev.get(), stream);
            cuda::sync_download(stream);
            const auto s8_dq = from_bf16(download_vec<uint16_t>(dq_dev.get(), sz(rows, cols)));
            SEPPIA_TEST_CHECK(check_rel_l2(
                ("s8tc_dequant_" + std::string(weights::name_of(fmt))).c_str(), s8_dq, dm.ref_vals, 5e-3));

            for (int m : {1, 4}) {
                const auto x_f = randn_bf16(rng, sz(m, cols), 0.5);
                DeviceArray<uint16_t> x_dev(to_bf16(x_f));
                DeviceArray<float> y_dev(sz(m, rows));
                kernels::dense::gemv(x_dev.get(), m, cols, ws, y_dev.get(), facts, paths, stream);
                cuda::sync_download(stream);
                const auto got = download_vec<float>(y_dev.get(), sz(m, rows));
                const auto ref = matmul_ref_f64(x_f, m, cols, dm.ref_vals, rows);
                SEPPIA_TEST_CHECK(check_dp4a_parity(
                    ("s8tc_gemv_" + std::string(weights::name_of(fmt))).c_str(), got, ref));
            }
        }
    }

    {
        const DenseMat dm_slice = make_dense(rng, 5, 256, F::iq1_s, 0.2);
        const auto sl_opt = weights::slice_rows(dm_slice.desc(), 1, 3);
        SEPPIA_TEST_CHECK(sl_opt.has_value());
        const weights::Dense sl = *sl_opt;
        const auto x_f = randn_bf16(rng, 256, 0.5);
        DeviceArray<uint16_t> x_dev(to_bf16(x_f));
        DeviceArray<float> y_dev(3);
        kernels::dense::gemv(x_dev.get(), 1, 256, sl, y_dev.get(), facts, paths, stream);
        cuda::sync_download(stream);
        const auto got = download_vec<float>(y_dev.get(), 3);
        std::vector<double> ref(3);
        for (int r = 0; r < 3; ++r) ref[sz(r)] = dm_slice.dot(r + 1, x_f.data());
        SEPPIA_TEST_CHECK(check_dp4a_parity("slice_odd_iq1_s", got, ref));
    }
}

void test_tail_safe_and_edge_cases(Rng& rng, const gpu::Facts& facts, const gpu::Paths& paths,
                                   Stream stream) {
    using F = weights::DenseFormat;
    struct ShapeCase {
        F fmt;
        int rows;
        int cols;
    };
    const ShapeCase k_shapes[] = {
        {F::mxfp4, 1, 32},
        {F::mxfp4, 1, 288},
        {F::mxfp4, 3, 288},
        {F::iq1_s, 1, 256},
        {F::iq3_s, 3, 768},
        {F::q2_0, 17, 512},
        {F::q4_1, 3, 288},
        {F::q5_1, 3, 288},
    };
    for (const ShapeCase& sc : k_shapes) {
        const DenseMat dm = make_dense(rng, sc.rows, sc.cols, sc.fmt, 0.2);
        const weights::Dense w = dm.desc();
        DeviceArray<uint16_t> dq_dev(sz(sc.rows, sc.cols));
        kernels::dense::dequant_rows(w, dq_dev.get(), stream);
        const auto x_f = randn_bf16(rng, sz(sc.cols), 0.5);
        DeviceArray<uint16_t> x_dev(to_bf16(x_f));
        DeviceArray<float> y_dev(sz(sc.rows));
        kernels::dense::gemv(x_dev.get(), 1, sc.cols, w, y_dev.get(), facts, paths, stream);
        cuda::sync_download(stream);
        const auto dq_f = from_bf16(download_vec<uint16_t>(dq_dev.get(), sz(sc.rows, sc.cols)));
        SEPPIA_TEST_CHECK(check_rel_l2("tail_dequant", dq_f, dm.ref_vals, 5e-3));
        const auto got = download_vec<float>(y_dev.get(), sz(sc.rows));
        const auto ref = matmul_ref_f64(x_f, 1, sc.cols, dm.ref_vals, sc.rows);
        SEPPIA_TEST_CHECK(check_dp4a_parity("tail_gemv", got, ref));
    }

    for (auto [fmt, r, c] : std::array<std::tuple<F, int, int>, 2>{
             {{F::mxfp8_block32, 33, 288}, {F::fp8_block, 129, 160}}}) {
        const MxDenseHolder mh = make_mx_dense(rng, r, c, fmt);
        DeviceArray<uint16_t> dq_dev(sz(r, c));
        kernels::dense::dequant_rows(mh.desc(), dq_dev.get(), stream);
        cuda::sync_download(stream);
        const auto dq_f = from_bf16(download_vec<uint16_t>(dq_dev.get(), sz(r, c)));
        SEPPIA_TEST_CHECK(check_rel_l2("tail_mx_dequant", dq_f, mh.ref_vals, 5e-3));
    }

    {
        std::vector<uint8_t> raw(sizeof(kernels::BlockQ2_0), 0xFFu);
        const uint16_t d = f32_to_f16(0.5f);
        std::memcpy(raw.data(), &d, 2);
        DeviceArray<uint8_t> w_dev(raw);
        DeviceArray<uint16_t> dq_dev(64);
        weights::Dense w{};
        w.data = w_dev.get();
        w.rows = 1;
        w.cols = 64;
        w.format = F::q2_0;
        kernels::dense::dequant_rows(w, dq_dev.get(), stream);
        cuda::sync_download(stream);
        const auto got = from_bf16(download_vec<uint16_t>(dq_dev.get(), 64));
        for (float v : got) SEPPIA_TEST_EQ(v, 1.0f);
    }

    {
        std::vector<uint8_t> raw(sizeof(kernels::BlockIQ1_M), 0u);
        raw[32] = 0x80u;
        const uint16_t d = f32_to_f16(1.0f);
        for (int k = 0; k < 4; ++k) {
            const uint16_t word = static_cast<uint16_t>(((d >> (4 * k)) & 0x0Fu) << 12);
            raw[48 + 2 * k] = static_cast<uint8_t>(word & 0xFFu);
            raw[48 + 2 * k + 1] = static_cast<uint8_t>(word >> 8);
        }
        DeviceArray<uint8_t> w_dev(raw);
        DeviceArray<uint16_t> dq_dev(256);
        weights::Dense w{};
        w.data = w_dev.get();
        w.rows = 1;
        w.cols = 256;
        w.format = F::iq1_m;
        kernels::dense::dequant_rows(w, dq_dev.get(), stream);
        cuda::sync_download(stream);
        const auto got = from_bf16(download_vec<uint16_t>(dq_dev.get(), 256));
        for (int j = 0; j < 8; ++j) SEPPIA_TEST_EQ(got[sz(j)], -0.875f);
        for (int j = 8; j < 16; ++j) SEPPIA_TEST_EQ(got[sz(j)], -1.125f);
    }

    {
        const DenseMat dm = make_dense(rng, 4, 256, F::iq2_s, 0.2);
        DeviceArray<uint16_t> x_zero(std::vector<uint16_t>(256, 0u));
        DeviceArray<float> y_dev(4);
        kernels::dense::gemv(x_zero.get(), 1, 256, dm.desc(), y_dev.get(), facts, paths, stream);
        cuda::sync_download(stream);
        for (float v : download_vec<float>(y_dev.get(), 4)) SEPPIA_TEST_EQ(v, 0.0f);
    }

    {
        std::vector<uint8_t> codes(64, 0x38u);
        std::vector<uint8_t> sc = {0x00u, 0xFFu};
        DeviceArray<uint8_t> c_dev(codes);
        DeviceArray<uint8_t> s_dev(sc);
        DeviceArray<uint16_t> dq_dev(64);
        weights::Dense w{};
        w.data = c_dev.get();
        w.scales = s_dev.get();
        w.rows = 1;
        w.cols = 64;
        w.format = F::mxfp8;
        kernels::dense::dequant_rows(w, dq_dev.get(), stream);
        cuda::sync_download(stream);
        const auto got = from_bf16(download_vec<uint16_t>(dq_dev.get(), 64));
        SEPPIA_TEST_CHECK(std::isfinite(got[0]));
        SEPPIA_TEST_CHECK(std::isnan(got[32]));
    }
}

void test_mx_decode_and_paired_gate_up(Rng& rng, const gpu::Facts& facts, const gpu::Paths& paths,
                                       Stream stream) {
    using F = weights::DenseFormat;
    for (F fmt : {F::mxfp8, F::mxfp8_block32, F::nvfp4, F::fp8_block}) {
        const int rows = 128;
        const int cols = 256;
        const MxDenseHolder wg = make_mx_dense(rng, rows, cols, fmt);
        const MxDenseHolder wu = make_mx_dense(rng, rows, cols, fmt);
        const auto x_f = randn_bf16(rng, sz(2, cols), 0.5);
        DeviceArray<uint16_t> x_dev(to_bf16(x_f));
        DeviceArray<uint16_t> y_dev(sz(2, rows));

        if (kernels::dense::supports_mx_mma(wg.desc(), 2, facts, paths)) {
            kernels::dense::mx_mma_bf16(x_dev.get(), 2, wg.desc(), y_dev.get(), facts, paths, stream);
            cuda::sync_download(stream);
            const auto got = from_bf16(download_vec<uint16_t>(y_dev.get(), sz(2, rows)));
            const auto ref = matmul_ref_f64(x_f, 2, cols, wg.ref_vals, rows);
            SEPPIA_TEST_CHECK(check_rel_l2(("mx_mma_" + std::string(weights::name_of(fmt))).c_str(),
                                           got, ref, 1.5e-2));
        }
        if (kernels::dense::supports_mx_mma_pair(wg.desc(), wu.desc(), 2, facts, paths)) {
            DeviceArray<uint16_t> gu_dev(sz(2, rows));
            kernels::dense::mx_mma_gate_up_bf16(x_dev.get(), 2, wg.desc(), wu.desc(), gu_dev.get(),
                                                facts, paths, stream);
            cuda::sync_download(stream);
            const auto got = from_bf16(download_vec<uint16_t>(gu_dev.get(), sz(2, rows)));
            const auto rg = matmul_ref_f64(x_f, 2, cols, wg.ref_vals, rows);
            const auto ru = matmul_ref_f64(x_f, 2, cols, wu.ref_vals, rows);
            std::vector<double> ref(sz(2, rows));
            for (std::size_t i = 0; i < ref.size(); ++i) {
                ref[i] = swiglu_ref_f64(rg[i], ru[i], false);
            }
            SEPPIA_TEST_CHECK(
                check_rel_l2(("mx_gate_up_" + std::string(weights::name_of(fmt))).c_str(), got, ref,
                             2e-2));
        }
    }
}

void test_moe_quant_matrix(Rng& rng, const gpu::Facts& facts, const gpu::Paths& paths,
                           Stream stream, bool fast) {
    using EF = weights::ExpertFormat;
    const kernels::moe::LaunchPolicy pol = nn::moe_policy(facts, paths);
    const int E = 4;
    const int H = 256;
    const int I = 256;
    const int top_k = 2;
    const kernels::moe::Shape shape{.hidden = H, .inter = I, .experts = E, .top_k = top_k, .softcap_act = false};
    const int m_dec = 2;
    const int tok_pre = fast ? 12 : 24;

    std::vector<int32_t> idx_dec = {0, 2, 1, 3};
    std::vector<float> wts_dec = {0.6f, 0.4f, 0.3f, 0.7f};
    DeviceArray<int32_t> idx_dec_dev(idx_dec);
    DeviceArray<float> wts_dec_dev(wts_dec);

    auto run_pair = [&](EF f13, EF f2, weights::GateUpLayout gu_layout, bool test_delta) {
        const std::size_t rb13 =
            (f13 == EF::mxfp8_block32) ? sz(H) : weights::storage_bytes(gguf_storage_of(f13), sz(H)).value();
        const std::size_t rb2 =
            (f2 == EF::mxfp8_block32) ? sz(I) : weights::storage_bytes(gguf_storage_of(f2), sz(I)).value();
        std::vector<uint8_t> raw13(sz(E, 2 * I) * rb13);
        std::vector<uint8_t> raw2(sz(E, H) * rb2);
        std::vector<uint8_t> sc13, sc2;
        std::vector<double> ref13(sz(E, 2 * I, H));
        std::vector<double> ref2(sz(E, H, I));

        auto fill_exp = [&](EF fmt, int rows_e, int cols_e, std::size_t rb, std::vector<uint8_t>& raw,
                            std::vector<uint8_t>& sc, std::vector<double>& ref) {
            if (fmt == EF::mxfp8_block32) {
                const int sc_r = (E * rows_e) / 32;
                const int sc_c = cols_e / 32;
                sc.resize(sz(sc_r, sc_c));
                for (uint8_t& b : sc) b = static_cast<uint8_t>(124 + (rng.next() % 5));
                for (int r = 0; r < E * rows_e; ++r) {
                    for (int c = 0; c < cols_e; ++c) {
                        const uint8_t code = f32_to_e4m3(static_cast<float>(rng.normal() * 1.2));
                        raw[sz(r, cols_e) + sz(c)] = code;
                        ref[sz(r, cols_e) + sz(c)] =
                            static_cast<double>(fp8_e4m3_to_f32(code)) *
                            static_cast<double>(ue8m0_to_f32(sc[sz(r >> 5, sc_c) + sz(c >> 5)]));
                    }
                }
            } else {
                const weights::Storage st = gguf_storage_of(fmt);
                std::vector<float> tmp(sz(cols_e));
                for (int r = 0; r < E * rows_e; ++r) {
                    uint8_t* rp = raw.data() + sz(r) * rb;
                    fill_gguf_row(rng, st, rp, cols_e, 0.2, GgufProfile::moe);
                    model::dequant_row_f32(st, rp, cols_e, tmp.data());
                    for (int c = 0; c < cols_e; ++c) ref[sz(r, cols_e) + sz(c)] = tmp[sz(c)];
                }
            }
        };
        fill_exp(f13, 2 * I, H, rb13, raw13, sc13, ref13);
        fill_exp(f2, H, I, rb2, raw2, sc2, ref2);

        DeviceArray<uint8_t> w13_dev(raw13);
        DeviceArray<uint8_t> w2_dev(raw2);
        std::optional<DeviceArray<uint8_t>> s13_dev, s2_dev;
        if (!sc13.empty()) s13_dev.emplace(sc13);
        if (!sc2.empty()) s2_dev.emplace(sc2);

        weights::Expert ex{};
        ex.w13 = w13_dev.get();
        ex.w13_scale = s13_dev ? s13_dev->get() : nullptr;
        ex.w2 = w2_dev.get();
        ex.w2_scale = s2_dev ? s2_dev->get() : nullptr;
        ex.w13_format = f13;
        ex.w2_format = f2;
        ex.gate_up = gu_layout;

        DeviceArray<int32_t> eids_dev(std::vector<int32_t>{0, 3});
        DeviceArray<uint16_t> dq_dev(sz(2, 2 * I, H));
        kernels::moe::dequant_experts(ex.w13, ex.w13_scale, nullptr, eids_dev.get(), 2, 2 * I, H,
                                      f13, dq_dev.get(), stream);
        cuda::sync_download(stream);
        const auto dq_f = from_bf16(download_vec<uint16_t>(dq_dev.get(), sz(2, 2 * I, H)));
        std::vector<double> dq_ref(sz(2, 2 * I, H));
        std::memcpy(dq_ref.data(), ref13.data(), sz(2 * I, H) * sizeof(double));
        std::memcpy(dq_ref.data() + sz(2 * I, H), ref13.data() + sz(3, 2 * I, H),
                    sz(2 * I, H) * sizeof(double));
        SEPPIA_TEST_CHECK(check_rel_l2(("moe_dq_" + std::string(weights::name_of(f13))).c_str(),
                                       dq_f, dq_ref, 5e-3));

        const auto x_f = randn_bf16(rng, sz(m_dec, H), 0.5);
        DeviceArray<uint16_t> x_dev(to_bf16(x_f));
        DeviceArray<uint16_t> act_dev(sz(m_dec * top_k, I));
        DeviceArray<float> out_dev(sz(m_dec, H));
        std::vector<float2> dgu_h(sz(m_dec * top_k, I));
        for (float2& d : dgu_h) {
            d.x = static_cast<float>(rng.normal() * 0.05);
            d.y = static_cast<float>(rng.normal() * 0.05);
        }
        DeviceArray<float2> dgu_dev(dgu_h);
        const float2* dgu_ptr = test_delta ? dgu_dev.get() : nullptr;

        const auto wb = kernels::moe::workspace_bytes(pol, m_dec, tok_pre, shape);
        DeviceArray<uint8_t> ws_buf(std::max<std::size_t>(wb.scratch_bytes, 256));
        DeviceArray<uint32_t> ws_cnt(std::max<std::size_t>(wb.counter_bytes / 4, 64));
        CUDA_CHECK(cudaMemsetAsync(ws_cnt.get(), 0, ws_cnt.bytes(), stream));
        kernels::moe::Workspace mws{ws_buf.get(), ws_buf.bytes(), ws_cnt.get(), ws_cnt.bytes()};

        kernels::moe::up(x_dev.get(), m_dec, idx_dec_dev.get(), ex, act_dev.get(), pol, stream,
                         shape, dgu_ptr, &mws);
        kernels::moe::down(act_dev.get(), m_dec, idx_dec_dev.get(), wts_dec_dev.get(), ex, nullptr,
                           nullptr, out_dev.get(), nullptr, mws, pol, stream, shape);
        cuda::sync_download(stream);

        std::vector<double> act_ref(sz(m_dec * top_k, I));
        for (int s = 0; s < m_dec * top_k; ++s) {
            const int tok = s / top_k;
            const int e = idx_dec[sz(s)];
            for (int j = 0; j < I; ++j) {
                const int rg = (gu_layout == weights::GateUpLayout::split) ? j : (2 * j);
                const int ru = (gu_layout == weights::GateUpLayout::split) ? (I + j) : (2 * j + 1);
                double g = 0.0, u = 0.0;
                for (int c = 0; c < H; ++c) {
                    const double xv = static_cast<double>(x_f[sz(tok, H) + sz(c)]);
                    g += xv * ref13[sz(e, 2 * I, H) + sz(rg, H) + sz(c)];
                    u += xv * ref13[sz(e, 2 * I, H) + sz(ru, H) + sz(c)];
                }
                if (test_delta) {
                    g += static_cast<double>(dgu_h[sz(s, I) + sz(j)].x);
                    u += static_cast<double>(dgu_h[sz(s, I) + sz(j)].y);
                }
                act_ref[sz(s, I) + sz(j)] =
                    static_cast<double>(bf16_round(static_cast<float>(swiglu_ref_f64(g, u, false))));
            }
        }
        std::vector<double> down_ref(sz(m_dec, H), 0.0);
        for (int tok = 0; tok < m_dec; ++tok) {
            for (int r = 0; r < H; ++r) {
                double sum = 0.0;
                for (int k = 0; k < top_k; ++k) {
                    const int s = tok * top_k + k;
                    const int e = idx_dec[sz(s)];
                    double dot = 0.0;
                    for (int j = 0; j < I; ++j) {
                        dot += act_ref[sz(s, I) + sz(j)] * ref2[sz(e, H, I) + sz(r, I) + sz(j)];
                    }
                    sum += static_cast<double>(wts_dec[sz(s)]) * dot;
                }
                down_ref[sz(tok, H) + sz(r)] = sum;
            }
        }
        const auto act_got = from_bf16(download_vec<uint16_t>(act_dev.get(), sz(m_dec * top_k, I)));
        const auto down_got = download_vec<float>(out_dev.get(), sz(m_dec, H));
        SEPPIA_TEST_CHECK(check_rel_l2(("moe_up_" + std::string(weights::name_of(f13))).c_str(),
                                       act_got, act_ref, 2.5e-2));
        SEPPIA_TEST_CHECK(check_rel_l2(("moe_down_" + std::string(weights::name_of(f2))).c_str(),
                                       down_got, down_ref, 2.5e-2));

        const auto xp_f = randn_bf16(rng, sz(tok_pre, H), 0.4);
        std::vector<int32_t> idx_p(sz(tok_pre, top_k));
        std::vector<float> wts_p(sz(tok_pre, top_k), 0.5f);
        for (int t = 0; t < tok_pre; ++t) {
            idx_p[sz(t, top_k) + 0] = t % E;
            idx_p[sz(t, top_k) + 1] = (t + 1) % E;
        }
        DeviceArray<uint16_t> xp_dev(to_bf16(xp_f));
        DeviceArray<int32_t> idxp_dev(idx_p);
        DeviceArray<float> wtsp_dev(wts_p);
        DeviceArray<uint16_t> actp_dev(sz(tok_pre * top_k, I));
        DeviceArray<uint16_t> dnp_dev(sz(tok_pre * top_k, H));
        DeviceArray<uint16_t> outp_dev(sz(tok_pre, H));
        const auto rw = kernels::moe::bind_route_work(mws, tok_pre, shape);
        kernels::moe::route(idxp_dev.get(), tok_pre, rw, stream);
        kernels::moe::wgemm_gate_up(ex, xp_dev.get(), tok_pre, rw, actp_dev.get(), pol, stream);
        kernels::moe::wgemm_down(ex, actp_dev.get(), tok_pre, rw, dnp_dev.get(), pol, stream);
        kernels::moe::combine(dnp_dev.get(), wtsp_dev.get(), tok_pre, outp_dev.get(), stream, shape);
        cuda::sync_download(stream);
        const auto outp_got = from_bf16(download_vec<uint16_t>(outp_dev.get(), sz(tok_pre, H)));
        std::vector<double> outp_ref(sz(tok_pre, H), 0.0);
        for (int t = 0; t < tok_pre; ++t) {
            for (int k = 0; k < top_k; ++k) {
                const int e = idx_p[sz(t, top_k) + sz(k)];
                std::vector<double> a(sz(I));
                for (int j = 0; j < I; ++j) {
                    const int rg = (gu_layout == weights::GateUpLayout::split) ? j : (2 * j);
                    const int ru = (gu_layout == weights::GateUpLayout::split) ? (I + j) : (2 * j + 1);
                    double g = 0.0, u = 0.0;
                    for (int c = 0; c < H; ++c) {
                        const double xv = static_cast<double>(xp_f[sz(t, H) + sz(c)]);
                        g += xv * ref13[sz(e, 2 * I, H) + sz(rg, H) + sz(c)];
                        u += xv * ref13[sz(e, 2 * I, H) + sz(ru, H) + sz(c)];
                    }
                    a[sz(j)] = static_cast<double>(bf16_round(static_cast<float>(swiglu_ref_f64(g, u, false))));
                }
                for (int r = 0; r < H; ++r) {
                    double d = 0.0;
                    for (int j = 0; j < I; ++j) d += a[sz(j)] * ref2[sz(e, H, I) + sz(r, I) + sz(j)];
                    outp_ref[sz(t, H) + sz(r)] += 0.5 * d;
                }
            }
        }
        SEPPIA_TEST_CHECK(check_rel_l2(("wgemm_" + std::string(weights::name_of(f13))).c_str(),
                                       outp_got, outp_ref, 3e-2));
    };

    run_pair(EF::q4_1, EF::q5_1, weights::GateUpLayout::split, true);
    run_pair(EF::q2_0, EF::mxfp4, weights::GateUpLayout::interleaved, false);
    run_pair(EF::iq1_s, EF::iq2_xs, weights::GateUpLayout::split, true);
    run_pair(EF::iq1_m, EF::iq2_xxs, weights::GateUpLayout::split, false);
    run_pair(EF::iq2_s, EF::iq3_xxs, weights::GateUpLayout::interleaved, false);
    run_pair(EF::iq3_s, EF::iq3_s, weights::GateUpLayout::split, false);
    run_pair(EF::mxfp8_block32, EF::mxfp8_block32, weights::GateUpLayout::split, true);

    {
        weights::Expert bad{};
        DeviceArray<uint8_t> d(64);
        DeviceArray<uint16_t> x(sz(H));
        DeviceArray<uint16_t> act(sz(top_k, I));
        bad.w13 = d.get();
        bad.w13_scale = d.get();
        bad.w13_format = EF::mxfp8_block32;
        bad.gate_up = weights::GateUpLayout::interleaved;
        SEPPIA_TEST_THROWS(kernels::moe::up(x.get(), 1, idx_dec_dev.get(), bad, act.get(), pol,
                                            stream, shape),
                           std::runtime_error);
        bad.gate_up = weights::GateUpLayout::split;
        bad.w13_scale = nullptr;
        SEPPIA_TEST_THROWS(kernels::moe::up(x.get(), 1, idx_dec_dev.get(), bad, act.get(), pol,
                                            stream, shape),
                           std::runtime_error);
    }
}

void test_graph_nn_and_vram_leak(Rng& rng, const gpu::Facts& facts, const gpu::Paths& paths,
                                 Stream stream) {
    using F = weights::DenseFormat;
    const DenseMat dm = make_dense(rng, 64, 256, F::iq3_s, 0.2);
    const std::size_t sb = kernels::dense::s8tc_matrix_bytes(F::iq3_s, 64, 256);
    DeviceArray<uint8_t> s8_dev(sb);
    kernels::dense::repack_to_s8tc(dm.desc().data, F::iq3_s, 64, 256, s8_dev.get(), stream);
    weights::Dense ws = dm.desc();
    ws.data = s8_dev.get();
    ws.layout = weights::DenseLayout::s8tc_16x32;

    const auto x_f = randn_bf16(rng, sz(2, 256), 0.5);
    DeviceArray<uint16_t> x_dev(to_bf16(x_f));
    DeviceArray<float> y_eager(sz(2, 64));
    DeviceArray<float> y_graph(sz(2, 64));
    kernels::dense::gemv(x_dev.get(), 2, 256, ws, y_eager.get(), facts, paths, stream);
    cuda::sync_download(stream);
    capture_and_run_once(stream, [&] {
        kernels::dense::gemv(x_dev.get(), 2, 256, ws, y_graph.get(), facts, paths, stream);
    });
    const auto ve = download_vec<float>(y_eager.get(), sz(2, 64));
    const auto vg = download_vec<float>(y_graph.get(), sz(2, 64));
    SEPPIA_TEST_CHECK(std::memcmp(ve.data(), vg.data(), ve.size() * sizeof(float)) == 0);

    {
        const MxDenseHolder mh = make_mx_dense(rng, 128, 256, F::mxfp8_block32);
        nn::LmHead head{};
        head.w = mh.desc();
        head.facts = &facts;
        head.paths = &paths;
        const auto hx = randn_bf16(rng, sz(16, 256), 0.5);
        DeviceArray<uint16_t> hx_dev(to_bf16(hx));
        DeviceArray<float> logits_dev(sz(16, 128));
        nn::Ctx mc = nn::Ctx::measure();
        head.forward(mc, nn::Tensor<const __nv_bfloat16>{reinterpret_cast<const __nv_bfloat16*>(hx_dev.get()), 16, 256},
                     nn::Tensor<float>{logits_dev.get(), 16, 128});
        cuda::Arena scratch(std::max<std::size_t>(mc.total_bytes(), 256));
        nn::Ctx live = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), stream);
        perf::set_console_echo(false);
        perf::state().reset_request();
        head.forward(live, nn::Tensor<const __nv_bfloat16>{reinterpret_cast<const __nv_bfloat16*>(hx_dev.get()), 16, 256},
                     nn::Tensor<float>{logits_dev.get(), 16, 128});
        cuda::sync_download(stream);
        const auto got = download_vec<float>(logits_dev.get(), sz(16, 128));
        const auto ref = matmul_ref_f64(hx, 16, 256, mh.ref_vals, 128);
        SEPPIA_TEST_CHECK(check_rel_l2("nn_lm_head_mxfp8_blk32", got, ref, 1.5e-2));
        if (!kernels::dense::supports_block_gemm_120a(head.w, 16, facts, paths) &&
            !kernels::dense::supports_mx_mma(head.w, 16, facts, paths)) {
            SEPPIA_TEST_CHECK(perf::state().format_warnings().find("head_dequant_fallback") !=
                              std::string::npos);
        }
        perf::state().reset_request();
        perf::set_console_echo(true);
    }

    {
        const DenseMat dm_lin = make_dense(rng, 64, 256, F::iq2_xs, 0.2);
        nn::Linear lin{};
        lin.w = dm_lin.desc();
        lin.facts = &facts;
        lin.paths = &paths;
        const auto lx = randn_bf16(rng, sz(2, 256), 0.5);
        DeviceArray<uint16_t> lx_dev(to_bf16(lx));
        DeviceArray<uint16_t> ly_dev(sz(2, 64));
        nn::Ctx mc = nn::Ctx::measure();
        lin.forward(mc, nn::Tensor<const __nv_bfloat16>{reinterpret_cast<const __nv_bfloat16*>(lx_dev.get()), 2, 256},
                    nn::Tensor<__nv_bfloat16>{reinterpret_cast<__nv_bfloat16*>(ly_dev.get()), 2, 64});
        cuda::Arena scratch(std::max<std::size_t>(mc.total_bytes(), 256));
        nn::Ctx live = nn::Ctx::over(scratch.at(0), scratch.capacity_bytes(), stream);
        lin.forward(live, nn::Tensor<const __nv_bfloat16>{reinterpret_cast<const __nv_bfloat16*>(lx_dev.get()), 2, 256},
                    nn::Tensor<__nv_bfloat16>{reinterpret_cast<__nv_bfloat16*>(ly_dev.get()), 2, 64});
        cuda::sync_download(stream);
        const auto got = from_bf16(download_vec<uint16_t>(ly_dev.get(), sz(2, 64)));
        const auto ref = matmul_ref_f64(lx, 2, 256, dm_lin.ref_vals, 64);
        SEPPIA_TEST_CHECK(check_dp4a_parity("nn_linear_iq2_xs", got, ref));
    }

    cuda::sync_download(stream);
    std::size_t free0 = 0, total0 = 0, free1 = 0, total1 = 0;
    CUDA_CHECK(cudaMemGetInfo(&free0, &total0));
    for (int iter = 0; iter < 3; ++iter) {
        kernels::dense::gemv(x_dev.get(), 2, 256, ws, y_eager.get(), facts, paths, stream);
    }
    cuda::sync_download(stream);
    CUDA_CHECK(cudaMemGetInfo(&free1, &total1));
    SEPPIA_TEST_EQ(free0, free1);
}

}  // namespace

int main(int argc, char** argv) {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    bool fast = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--fast") == 0) fast = true;
    }
    return seppia::test::run("kernels_quant_matrix", [fast] {
        GpuContext gpu;
        const gpu::Facts& facts = gpu.facts;
        const gpu::Paths& paths = gpu.paths;
        Stream stream = gpu.stream.get();
        Rng rng(0x5E991A01ULL);

        test_dense_gguf_and_s8tc(rng, facts, paths, stream, fast);
        test_tail_safe_and_edge_cases(rng, facts, paths, stream);
        test_mx_decode_and_paired_gate_up(rng, facts, paths, stream);
        test_moe_quant_matrix(rng, facts, paths, stream, fast);
        test_graph_nn_and_vram_leak(rng, facts, paths, stream);
    });
}
