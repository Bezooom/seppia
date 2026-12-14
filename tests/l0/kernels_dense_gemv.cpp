#include "l0_common.h"

#include "kernels/common/quant_blocks.cuh"
#include "kernels/dense/dense.h"
#include "kernels/dense/small_gemm.h"
#include "models/common/nvfp4_reorder.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <optional>
#include <vector>
#include "models/inkling2/arch.h"

using namespace seppia;
using namespace seppia::test::l0;
namespace dense = seppia::kernels::dense;
namespace kq = seppia::kernels;

namespace {

constexpr int k_h = seppia::models::inkling2::k_hidden;

weights::Storage storage_of(weights::DenseFormat fmt) {
    switch (fmt) {
        case weights::DenseFormat::q4_0: return weights::Storage::q4_0;
        case weights::DenseFormat::q5_0: return weights::Storage::q5_0;
        case weights::DenseFormat::q8_0: return weights::Storage::q8_0;
        case weights::DenseFormat::q4_k: return weights::Storage::q4_k;
        case weights::DenseFormat::q5_k: return weights::Storage::q5_k;
        case weights::DenseFormat::q6_k: return weights::Storage::q6_k;
        case weights::DenseFormat::iq4_nl: return weights::Storage::iq4_nl;
        case weights::DenseFormat::iq4_xs: return weights::Storage::iq4_xs;
        default: SEPPIA_TEST_CHECK(false); return weights::Storage::f32;
    }
}

bool is_dp4a_gguf(weights::DenseFormat fmt, int cols) {
    using F = weights::DenseFormat;
    return (cols % 256 == 0) &&
           (fmt == F::q8_0 || fmt == F::q4_k || fmt == F::q5_k || fmt == F::q6_k ||
            fmt == F::iq4_xs);
}

bool check_dp4a_parity(const char* what, const std::vector<float>& got,
                       const std::vector<double>& ref) {
    SEPPIA_TEST_EQ(got.size(), ref.size());
    double err2 = 0.0;
    double ref2 = 0.0;
    double max_abs = 0.0;
    bool finite_ok = true;
    for (std::size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) finite_ok = false;
        const double d = std::fabs(static_cast<double>(got[i]) - ref[i]);
        err2 += d * d;
        ref2 += ref[i] * ref[i];
        if (d > max_abs) max_abs = d;
    }
    const double rms_ref = got.empty() ? 0.0 : std::sqrt(ref2 / static_cast<double>(got.size()));
    const double rel_l2 = ref2 > 0.0 ? std::sqrt(err2 / ref2) : std::sqrt(err2);
    const double max_tol = 0.05 * rms_ref + 1e-3;
    const double rel_bar = got.size() < 16 ? 2.5e-2 : 1.5e-2;
    const bool ok = finite_ok && (rel_l2 < rel_bar) && (max_abs <= max_tol);
    std::printf("%s %s: n=%zu rel_l2=%.5f max_abs=%.5f (tol=%.5f rms=%.5f)\n",
                ok ? "PASS" : "FAIL", what, got.size(), rel_l2, max_abs, max_tol, rms_ref);
    return ok;
}

struct DenseMat {
    int rows = 0;
    int cols = 0;
    weights::DenseFormat fmt = weights::DenseFormat::bf16;
    int group_elems = 0;
    bool has_zeros = false;
    std::vector<double> ref_vals;
    std::vector<float> row_scales;
    std::optional<DeviceArray<uint8_t>> data;
    std::optional<DeviceArray<uint8_t>> scales;
    std::optional<DeviceArray<uint8_t>> zeros;
    const int32_t* row_map = nullptr;

    weights::Dense desc(int override_rows = -1) const {
        weights::Dense d{};
        d.data = data->get();
        d.scales = scales ? scales->get() : nullptr;
        d.zeros = zeros ? zeros->get() : nullptr;
        d.row_map = row_map;
        d.rows = override_rows > 0 ? override_rows : rows;
        d.cols = cols;
        d.group_elems = group_elems;
        d.format = fmt;
        return d;
    }

    double dot(int r, const float* x) const {
        double s = 0.0;
        const double* row = &ref_vals[static_cast<std::size_t>(r) * cols];
        for (int k = 0; k < cols; ++k) s += row[k] * static_cast<double>(x[k]);
        return s;
    }
};

DenseMat make_dense(Rng& rng, int rows, int cols, weights::DenseFormat fmt, double sd,
                    bool with_zeros = true) {
    DenseMat m;
    m.rows = rows;
    m.cols = cols;
    m.fmt = fmt;
    m.ref_vals.resize(static_cast<std::size_t>(rows) * cols);

    if (fmt == weights::DenseFormat::bf16) {
        const auto v = randn_bf16(rng, static_cast<std::size_t>(rows) * cols, sd);
        for (std::size_t i = 0; i < v.size(); ++i) m.ref_vals[i] = v[i];
        const auto b = to_bf16(v);
        std::vector<uint8_t> bytes(b.size() * 2);
        std::memcpy(bytes.data(), b.data(), bytes.size());
        m.data.emplace(bytes);
    } else if (fmt == weights::DenseFormat::fp8) {
        std::vector<uint8_t> codes(static_cast<std::size_t>(rows) * cols);
        m.row_scales.resize(rows);
        for (int r = 0; r < rows; ++r) {
            m.row_scales[r] = static_cast<float>(sd / 64.0 * rng.uniform(0.5, 1.5));
            for (int k = 0; k < cols; ++k) {
                const uint8_t c = f32_to_e4m3(static_cast<float>(rng.normal() * 64.0));
                codes[static_cast<std::size_t>(r) * cols + k] = c;
                m.ref_vals[static_cast<std::size_t>(r) * cols + k] =
                    static_cast<double>(fp8_e4m3_to_f32(c)) * static_cast<double>(m.row_scales[r]);
            }
        }
        m.data.emplace(codes);
        std::vector<uint8_t> sb(m.row_scales.size() * sizeof(float));
        std::memcpy(sb.data(), m.row_scales.data(), sb.size());
        m.scales.emplace(sb);
    } else if (fmt == weights::DenseFormat::int8) {
        std::vector<uint8_t> codes(static_cast<std::size_t>(rows) * cols);
        m.row_scales.resize(rows);
        for (int r = 0; r < rows; ++r) {
            m.row_scales[r] = static_cast<float>(sd / 64.0 * rng.uniform(0.5, 1.5));
            for (int k = 0; k < cols; k += 4) {
                int q[4];
                for (int j = 0; j < 4; ++j) {
                    q[j] = static_cast<int>(rng.uniform() * 255.0) - 127;
                    m.ref_vals[static_cast<std::size_t>(r) * cols + k + j] =
                        static_cast<double>(q[j]) * static_cast<double>(m.row_scales[r]);
                }
                pack_int8_sm(q, &codes[static_cast<std::size_t>(r) * cols + k]);
            }
        }
        m.data.emplace(codes);
        std::vector<uint8_t> sb(m.row_scales.size() * sizeof(float));
        std::memcpy(sb.data(), m.row_scales.data(), sb.size());
        m.scales.emplace(sb);
    } else if (fmt == weights::DenseFormat::int4) {
        m.group_elems = 128;
        m.has_zeros = with_zeros;
        const int ng = cols / 128;
        std::vector<uint32_t> words(static_cast<std::size_t>(rows) * (cols / 8));
        std::vector<uint16_t> scales(static_cast<std::size_t>(rows) * ng);
        const std::size_t zstride = static_cast<std::size_t>((ng + 1) / 2);
        std::vector<uint8_t> zeros(static_cast<std::size_t>(rows) * zstride, 0);
        for (int r = 0; r < rows; ++r) {
            for (int g = 0; g < ng; ++g) {
                const float sc_f = static_cast<float>(sd * rng.uniform(0.3, 1.5));
                const uint16_t sc_h = f32_to_f16(sc_f);
                const float sc = f16_to_f32(sc_h);
                scales[static_cast<std::size_t>(r) * ng + g] = sc_h;
                int z = 8;
                if (with_zeros) {
                    z = static_cast<int>(rng.next() % 16);
                    uint8_t& zb = zeros[static_cast<std::size_t>(r) * zstride + (g >> 1)];
                    if (g & 1) zb = static_cast<uint8_t>((zb & 0x0Fu) | (z << 4));
                    else zb = static_cast<uint8_t>((zb & 0xF0u) | z);
                }
                for (int wi = 0; wi < 16; ++wi) {
                    uint32_t w = 0;
                    for (int ni = 0; ni < 8; ++ni) {
                        const int q = static_cast<int>(rng.next() % 16);
                        w |= static_cast<uint32_t>(q) << (4 * ni);
                        const int k = g * 128 + wi * 8 + ni;
                        m.ref_vals[static_cast<std::size_t>(r) * cols + k] =
                            (static_cast<double>(q) - static_cast<double>(z)) * static_cast<double>(sc);
                    }
                    words[static_cast<std::size_t>(r) * (cols / 8) + g * 16 + wi] = w;
                }
            }
        }
        std::vector<uint8_t> wb(words.size() * 4), sb(scales.size() * 2);
        std::memcpy(wb.data(), words.data(), wb.size());
        std::memcpy(sb.data(), scales.data(), sb.size());
        m.data.emplace(wb);
        m.scales.emplace(sb);
        if (with_zeros) m.zeros.emplace(zeros);
    } else {
        const weights::Storage st = storage_of(fmt);
        const std::size_t row_bytes = weights::storage_bytes(st, static_cast<std::size_t>(cols)).value();
        std::vector<uint8_t> raw(static_cast<std::size_t>(rows) * row_bytes);
        std::vector<float> tmp(static_cast<std::size_t>(cols));
        for (int r = 0; r < rows; ++r) {
            uint8_t* rp = raw.data() + static_cast<std::size_t>(r) * row_bytes;
            if (fmt == weights::DenseFormat::q4_0) {
                for (int b = 0; b < cols / 32; ++b) {
                    kq::BlockQ4_0 blk{};
                    blk.d = f32_to_f16(static_cast<float>(sd / 6.0 * rng.uniform(0.5, 1.5)));
                    for (uint8_t& q : blk.qs) q = static_cast<uint8_t>(rng.next() & 0xFFu);
                    std::memcpy(rp + b * sizeof(blk), &blk, sizeof(blk));
                }
            } else if (fmt == weights::DenseFormat::q5_0) {
                for (int b = 0; b < cols / 32; ++b) {
                    kq::BlockQ5_0 blk{};
                    blk.d = f32_to_f16(static_cast<float>(sd / 12.0 * rng.uniform(0.5, 1.5)));
                    for (uint8_t& q : blk.qh) q = static_cast<uint8_t>(rng.next() & 0xFFu);
                    for (uint8_t& q : blk.qs) q = static_cast<uint8_t>(rng.next() & 0xFFu);
                    std::memcpy(rp + b * sizeof(blk), &blk, sizeof(blk));
                }
            } else if (fmt == weights::DenseFormat::iq4_nl) {
                for (int b = 0; b < cols / 32; ++b) {
                    kq::BlockIQ4_NL blk{};
                    blk.d = f32_to_f16(static_cast<float>(sd / 64.0 * rng.uniform(0.5, 1.5)));
                    for (uint8_t& q : blk.qs) q = static_cast<uint8_t>(rng.next() & 0xFFu);
                    std::memcpy(rp + b * sizeof(blk), &blk, sizeof(blk));
                }
            } else if (fmt == weights::DenseFormat::q8_0) {
                for (int b = 0; b < cols / 32; ++b) {
                    kq::BlockQ8_0 blk{};
                    blk.d = f32_to_f16(static_cast<float>(sd / 64.0 * rng.uniform(0.5, 1.5)));
                    for (int j = 0; j < 32; ++j) {
                        blk.qs[j] = static_cast<int8_t>(static_cast<int>(rng.next() % 255) - 127);
                    }
                    std::memcpy(rp + b * sizeof(blk), &blk, sizeof(blk));
                }
            } else if (fmt == weights::DenseFormat::q4_k) {
                for (int b = 0; b < cols / 256; ++b) {
                    kq::BlockQ4_K blk{};
                    blk.d = f32_to_f16(static_cast<float>(sd / 8.0 * rng.uniform(0.5, 1.5)));
                    blk.dmin = f32_to_f16(static_cast<float>(sd / 12.0 * rng.uniform(0.2, 1.0)));
                    for (uint8_t& sc : blk.scales) sc = static_cast<uint8_t>(rng.next() & 0xFFu);
                    for (uint8_t& q : blk.qs) q = static_cast<uint8_t>(rng.next() & 0xFFu);
                    std::memcpy(rp + b * sizeof(blk), &blk, sizeof(blk));
                }
            } else if (fmt == weights::DenseFormat::q5_k) {
                for (int b = 0; b < cols / 256; ++b) {
                    kq::BlockQ5_K blk{};
                    blk.d = f32_to_f16(static_cast<float>(sd / 12.0 * rng.uniform(0.5, 1.5)));
                    blk.dmin = f32_to_f16(static_cast<float>(sd / 16.0 * rng.uniform(0.2, 1.0)));
                    for (uint8_t& sc : blk.scales) sc = static_cast<uint8_t>(rng.next() & 0xFFu);
                    for (uint8_t& q : blk.qh) q = static_cast<uint8_t>(rng.next() & 0xFFu);
                    for (uint8_t& q : blk.qs) q = static_cast<uint8_t>(rng.next() & 0xFFu);
                    std::memcpy(rp + b * sizeof(blk), &blk, sizeof(blk));
                }
            } else if (fmt == weights::DenseFormat::iq4_xs) {
                for (int b = 0; b < cols / 256; ++b) {
                    kq::BlockIQ4_XS blk{};
                    blk.d = f32_to_f16(static_cast<float>(sd / 64.0 * rng.uniform(0.5, 1.5)));
                    blk.scales_h = static_cast<uint16_t>(rng.next() & 0xFFFFu);
                    for (uint8_t& sl : blk.scales_l) sl = static_cast<uint8_t>(rng.next() & 0xFFu);
                    for (uint8_t& q : blk.qs) q = static_cast<uint8_t>(rng.next() & 0xFFu);
                    std::memcpy(rp + b * sizeof(blk), &blk, sizeof(blk));
                }
            } else {
                for (int b = 0; b < cols / 256; ++b) {
                    kq::BlockQ6_K blk{};
                    blk.d = f32_to_f16(static_cast<float>(sd / 16.0 * rng.uniform(0.5, 1.5)));
                    for (uint8_t& x : blk.ql) x = static_cast<uint8_t>(rng.next() & 0xFFu);
                    for (uint8_t& x : blk.qh) x = static_cast<uint8_t>(rng.next() & 0xFFu);
                    for (int8_t& x : blk.scales) x = static_cast<int8_t>(static_cast<int>(rng.next() % 127) - 63);
                    std::memcpy(rp + b * sizeof(blk), &blk, sizeof(blk));
                }
            }
            model::dequant_row_f32(st, rp, cols, tmp.data());
            for (int k = 0; k < cols; ++k) {
                m.ref_vals[static_cast<std::size_t>(r) * cols + k] = tmp[k];
            }
        }
        m.data.emplace(raw);
    }
    return m;
}

bool test_proj(const GpuContext& ctx, Rng& rng, int m, weights::DenseFormat fmt, bool full,
               bool single_input, bool zeros = true) {
    const std::vector<int> seg = proj_segments(full, single_input);
    const int nseg = static_cast<int>(seg.size() / 3);
    const int total_rows = seg[seg.size() - 2];
    const DenseMat w = make_dense(rng, total_rows, k_h, fmt, 0.03, zeros);
    const std::vector<float> x = randn_bf16(rng, static_cast<std::size_t>(3) * m * k_h, 1.0);
    DeviceArray<uint16_t> dx(to_bf16(x));
    DeviceArray<int> dseg(seg);
    DeviceArray<float> out(static_cast<std::size_t>(m) * total_rows);

    dense::proj(dx.get(), m, w.desc(), dseg.get(), nseg, out.get(), ctx.facts, ctx.paths,
                ctx.stream.get());
    ctx.sync();
    const auto got = out.download();
    std::vector<double> ref(got.size()), rnd(got.size());
    for (int s = 0; s < nseg; ++s) {
        for (int r = seg[3 * s]; r < seg[3 * s + 1]; ++r) {
            for (int i = 0; i < m; ++i) {
                const double v = w.dot(r, &x[(static_cast<std::size_t>(seg[3 * s + 2]) * m + i) * k_h]);
                ref[static_cast<std::size_t>(i) * total_rows + r] = v;
                rnd[static_cast<std::size_t>(i) * total_rows + r] = rbf(v);
            }
        }
    }
    char what[96];
    std::snprintf(what, sizeof(what), "proj M=%d %.*s %s%s", m,
                  static_cast<int>(weights::name_of(fmt).size()), weights::name_of(fmt).data(),
                  full ? "full" : "sliding", zeros ? "" : " nozeros");
    if (is_dp4a_gguf(fmt, k_h)) return check_dp4a_parity(what, got, ref);
    return OracleCheck{what, 1.0 / 64.0, 2e-5, 0.02}(got, ref, &rnd);
}

bool test_proj_row_map(const GpuContext& ctx, Rng& rng, int m, weights::DenseFormat fmt) {
    const int src_rows = 1024;
    const int mapped_rows = 512;
    DenseMat w = make_dense(rng, src_rows, k_h, fmt, 0.03);
    std::vector<int32_t> map(mapped_rows);
    for (int r = 0; r < mapped_rows; ++r) map[r] = static_cast<int32_t>(rng.next() % src_rows);
    DeviceArray<int32_t> dmap(map);
    w.row_map = dmap.get();

    const std::vector<float> x = randn_bf16(rng, static_cast<std::size_t>(3) * m * k_h, 1.0);
    DeviceArray<uint16_t> dx(to_bf16(x));
    DeviceArray<int> dseg(std::vector<int>{0, mapped_rows, 0});
    DeviceArray<float> out(static_cast<std::size_t>(m) * mapped_rows);

    dense::proj(dx.get(), m, w.desc(mapped_rows), dseg.get(), 1, out.get(), ctx.facts, ctx.paths,
                ctx.stream.get());
    ctx.sync();
    const auto got = out.download();
    std::vector<double> ref(got.size()), rnd(got.size());
    for (int r = 0; r < mapped_rows; ++r) {
        for (int i = 0; i < m; ++i) {
            const double v = w.dot(map[r], &x[static_cast<std::size_t>(i) * k_h]);
            ref[static_cast<std::size_t>(i) * mapped_rows + r] = v;
            rnd[static_cast<std::size_t>(i) * mapped_rows + r] = rbf(v);
        }
    }
    char what[64];
    std::snprintf(what, sizeof(what), "proj row_map M=%d %.*s", m,
                  static_cast<int>(weights::name_of(fmt).size()), weights::name_of(fmt).data());
    if (is_dp4a_gguf(fmt, k_h)) return check_dp4a_parity(what, got, ref);
    return OracleCheck{what, 1.0 / 64.0, 2e-5, 0.02}(got, ref, &rnd);
}

bool test_gemv(const GpuContext& ctx, Rng& rng, int m, int rows, int k, weights::DenseFormat fmt) {
    const DenseMat w = make_dense(rng, rows, k, fmt, 0.04);
    const std::vector<float> x = randn_bf16(rng, static_cast<std::size_t>(m) * k, 1.0);
    DeviceArray<uint16_t> dx(to_bf16(x));
    DeviceArray<float> out(static_cast<std::size_t>(m) * rows);

    dense::gemv(dx.get(), m, k, w.desc(), out.get(), ctx.facts, ctx.paths, ctx.stream.get());
    ctx.sync();
    const auto got = out.download();
    std::vector<double> ref(got.size()), rnd(got.size());
    for (int i = 0; i < m; ++i) {
        for (int r = 0; r < rows; ++r) {
            const double v = w.dot(r, &x[static_cast<std::size_t>(i) * k]);
            ref[static_cast<std::size_t>(i) * rows + r] = v;
            rnd[static_cast<std::size_t>(i) * rows + r] = rbf(v);
        }
    }
    char what[80];
    std::snprintf(what, sizeof(what), "gemv M=%d [%d,%d] %.*s", m, rows, k,
                  static_cast<int>(weights::name_of(fmt).size()), weights::name_of(fmt).data());
    if (is_dp4a_gguf(fmt, k)) return check_dp4a_parity(what, got, ref);
    return OracleCheck{what, 1.0 / 64.0, 2e-5, 0.02}(got, ref, &rnd);
}

bool test_gemv_bf16(const GpuContext& ctx, Rng& rng, int m, int rows, int k,
                    weights::DenseFormat fmt) {
    const DenseMat w = make_dense(rng, rows, k, fmt, 0.04);
    const std::vector<float> x = randn_bf16(rng, static_cast<std::size_t>(m) * k, 1.0);
    DeviceArray<uint16_t> dx(to_bf16(x));
    DeviceArray<uint16_t> out_bf16(static_cast<std::size_t>(m) * rows);

    dense::gemv_bf16(dx.get(), m, k, w.desc(), out_bf16.get(), ctx.facts, ctx.paths,
                     ctx.stream.get());
    ctx.sync();
    const auto got = bf16_download(out_bf16);
    std::vector<double> ref(got.size()), rnd(got.size());
    for (int i = 0; i < m; ++i) {
        for (int r = 0; r < rows; ++r) {
            const double v = w.dot(r, &x[static_cast<std::size_t>(i) * k]);
            ref[static_cast<std::size_t>(i) * rows + r] = v;
            rnd[static_cast<std::size_t>(i) * rows + r] = rbf(v);
        }
    }
    char what[80];
    std::snprintf(what, sizeof(what), "gemv_bf16 M=%d [%d,%d] %.*s", m, rows, k,
                  static_cast<int>(weights::name_of(fmt).size()), weights::name_of(fmt).data());
    if (is_dp4a_gguf(fmt, k)) return check_dp4a_parity(what, got, ref);
    return OracleCheck{what, 1.0 / 64.0, 2e-5, 0.02}(got, ref, &rnd);
}

bool test_dequant_and_quantize(const GpuContext& ctx, Rng& rng, weights::DenseFormat fmt) {
    const int rows = 32;
    const int cols = 512;
    const DenseMat w = make_dense(rng, rows, cols, fmt, 0.05);
    DeviceArray<uint16_t> out(static_cast<std::size_t>(rows) * cols);
    dense::dequant_rows(w.desc(), out.get(), ctx.stream.get());
    ctx.sync();
    const auto got = bf16_download(out);
    std::vector<double> rnd(got.size());
    for (std::size_t i = 0; i < rnd.size(); ++i) rnd[i] = rbf(w.ref_vals[i]);
    char what[64];
    std::snprintf(what, sizeof(what), "dequant_rows %.*s",
                  static_cast<int>(weights::name_of(fmt).size()), weights::name_of(fmt).data());
    bool ok = OracleCheck{what, 1.0 / 128.0, 1e-5, 0.01}(got, w.ref_vals, &rnd);

    if (fmt == weights::DenseFormat::fp8) {
        const std::vector<float> src = randn_bf16(rng, static_cast<std::size_t>(rows) * cols, 0.04);
        DeviceArray<uint16_t> dsrc(to_bf16(src));
        DeviceArray<uint8_t> dq(static_cast<std::size_t>(rows) * cols);
        DeviceArray<float> ds(rows);
        dense::quantize_fp8_rows(dsrc.get(), rows, cols, dq.get(), ds.get(), ctx.stream.get());
        ctx.sync();
        const auto gq = dq.download();
        const auto gs = ds.download();
        std::size_t bad = 0;
        for (int r = 0; r < rows; ++r) {
            float amax = 0.0f;
            for (int c = 0; c < cols; ++c) amax = std::max(amax, std::fabs(src[static_cast<std::size_t>(r) * cols + c]));
            const float sc = amax / 448.0f;
            if (gs[r] != sc) ++bad;
            for (int c = 0; c < cols; ++c) {
                const uint8_t want = sc > 0.0f ? f32_to_e4m3(src[static_cast<std::size_t>(r) * cols + c] / sc) : 0;
                if (gq[static_cast<std::size_t>(r) * cols + c] != want) ++bad;
            }
        }
        std::printf("%s quantize_fp8_rows: %zu mismatches\n", bad == 0 ? "PASS" : "FAIL", bad);
        ok &= (bad == 0);
    } else if (fmt == weights::DenseFormat::int8) {
        const std::vector<float> src = randn_bf16(rng, static_cast<std::size_t>(rows) * cols, 0.04);
        DeviceArray<uint16_t> dsrc(to_bf16(src));
        DeviceArray<uint8_t> dq(static_cast<std::size_t>(rows) * cols);
        DeviceArray<float> ds(rows);
        dense::quantize_int8_rows(dsrc.get(), rows, cols, dq.get(), ds.get(), ctx.stream.get());
        ctx.sync();
        const auto gq = dq.download();
        const auto gs = ds.download();
        std::size_t bad = 0;
        for (int r = 0; r < rows; ++r) {
            float amax = 0.0f;
            for (int c = 0; c < cols; ++c) amax = std::max(amax, std::fabs(src[static_cast<std::size_t>(r) * cols + c]));
            const float sc = amax / 127.0f;
            if (gs[r] != sc) ++bad;
            for (int c = 0; c < cols; c += 4) {
                int want[4];
                for (int j = 0; j < 4; ++j) {
                    want[j] = sc > 0.0f ? static_cast<int>(std::clamp(
                                              std::nearbyint(src[static_cast<std::size_t>(r) * cols + c + j] / sc),
                                              -127.0f, 127.0f))
                                        : 0;
                }
                uint8_t packed[4];
                pack_int8_sm(want, packed);
                for (int j = 0; j < 4; ++j) {
                    if (gq[static_cast<std::size_t>(r) * cols + c + j] != packed[j]) ++bad;
                }
            }
        }
        std::printf("%s quantize_int8_rows: %zu mismatches\n", bad == 0 ? "PASS" : "FAIL", bad);
        ok &= (bad == 0);
    }
    return ok;
}

bool test_dequant_fp8_rows(const GpuContext& ctx, Rng& rng, weights::DenseFormat fmt,
                           int rows = 70, int cols = 512) {
    const DenseMat w = make_dense(rng, rows, cols, fmt, 0.05);
    const weights::Dense wd = w.desc();

    DeviceArray<uint8_t> d_fp8(static_cast<std::size_t>(rows) * cols);
    DeviceArray<float> d_fp8_s(rows);
    dense::dequant_fp8_rows(wd, d_fp8.get(), d_fp8_s.get(), ctx.stream.get());
    ctx.sync();

    const auto h_fp8 = d_fp8.download();
    const auto h_fp8_s = d_fp8_s.download();

    std::vector<float> got_fp8(w.ref_vals.size());
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            const std::size_t idx = static_cast<std::size_t>(r) * cols + c;
            got_fp8[idx] = fp8_e4m3_to_f32(h_fp8[idx]) * h_fp8_s[r];
        }
    }
    char what_fp8[96];
    std::snprintf(what_fp8, sizeof(what_fp8), "dequant_fp8_rows %.*s %dx%d",
                  static_cast<int>(weights::name_of(fmt).size()), weights::name_of(fmt).data(),
                  rows, cols);
    return OracleCheck{what_fp8, 0.1, 0.06, 0.05}(got_fp8, w.ref_vals);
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
    const std::size_t n = static_cast<std::size_t>(m) * k_h;
    std::vector<std::vector<float>> blocks;
    std::vector<DeviceArray<float>> dblocks;
    for (int i = 0; i < c.nb; ++i) {
        blocks.push_back(randn(rng, n, rng.uniform(0.5, 2.5)));
        dblocks.emplace_back(blocks.back());
    }
    std::vector<uint64_t> ptr_bits(c.nb);
    for (int i = 0; i < c.nb; ++i) {
        const float* p = dblocks[i].get();
        std::memcpy(&ptr_bits[i], &p, sizeof(p));
    }
    DeviceArray<uint64_t> table(ptr_bits.empty() ? std::vector<uint64_t>{0} : ptr_bits);

    const std::vector<float> base = randn(rng, n, 1.0);
    const std::vector<float> write = randn(rng, n, 0.7);
    std::vector<float> r = randn(rng, k_h, 1.0);
    double rn = 0.0;
    for (float v : r) rn += static_cast<double>(v) * v;
    for (float& v : r) v = static_cast<float>(v / std::sqrt(rn));
    const std::vector<float> det = randn(rng, k_h, 0.05);
    const std::vector<float> steer = randn(rng, k_h, 0.4);
    const float abl_floor = (c.abl == edit::AblationKind::gated) ? 0.0f : std::numeric_limits<float>::lowest();
    const std::vector<float> params = {0.8f, c.abl_offset, abl_floor, c.det_thresh};

    const std::vector<float> q = randn(rng, static_cast<std::size_t>(c.q) * k_h, 0.05);
    std::vector<float> nw = randn(rng, static_cast<std::size_t>(c.q) * k_h, 0.1, 1.0);
    const std::vector<float> csrc = randn(rng, static_cast<std::size_t>(m) * 3 * k_h, 1.0);

    DeviceArray<float> dbase(base), dwrite(write), dr(r), ddet(det), dsteer(steer), dparams(params);
    DeviceArray<float> dq(q), dnw(nw), dpart(n), dof(static_cast<std::size_t>(c.q) * n);
    DeviceArray<float> dcsrc(csrc), dcdst(static_cast<std::size_t>(m) * 2 * 1024);
    DeviceArray<uint16_t> dob(static_cast<std::size_t>(c.q) * n), dnew16(static_cast<std::size_t>(m) * 2 * k_h),
        dcopy16(static_cast<std::size_t>(m) * 2 * k_h);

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
    args.partial_out = c.partial ? dpart.get() : nullptr;
    const bool skip = (c.nb == 0 && c.q == 1);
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
        if (copy_out) {
            args.out_copy = dcopy16.get();
            args.out_copy_stride = 2 * k_h;
        }
        args.copies[0] = dense::MixRowCopy{dcsrc.get() + 400, 3 * k_h, dcdst.get(), 1024, 1024};
        args.copies[1] = dense::MixRowCopy{dcsrc.get() + 4000, 3 * k_h,
                                           dcdst.get() + static_cast<std::size_t>(m) * 1024, 1024, 1024};
    }

    dense::mix(args, ctx.paths, ctx.stream.get());
    ctx.sync();

    std::vector<double> ref_nw(n), ref_f32(static_cast<std::size_t>(c.q) * n),
        ref_b(static_cast<std::size_t>(c.q) * n), ref_br(static_cast<std::size_t>(c.q) * n);
    for (int i = 0; i < m; ++i) {
        const float* y = &write[static_cast<std::size_t>(i) * k_h];
        double d = 0.0, dd = 0.0;
        for (int k = 0; k < k_h; ++k) {
            d += static_cast<double>(y[k]) * r[k];
            dd += static_cast<double>(y[k]) * det[k];
        }
        double coeff = 0.0;
        if (c.abl == edit::AblationKind::plain || c.abl == edit::AblationKind::gated) {
            coeff = params[0] * std::max(d - static_cast<double>(params[1]), static_cast<double>(params[2]));
        } else if (c.abl == edit::AblationKind::detected) {
            coeff = (dd > static_cast<double>(params[3]))
                        ? params[0] * std::max(d - static_cast<double>(params[1]), static_cast<double>(params[2]))
                        : 0.0;
        }
        for (int k = 0; k < k_h; ++k) {
            double v = c.base ? base[static_cast<std::size_t>(i) * k_h + k] : 0.0;
            if (c.write) {
                v += (c.abl != edit::AblationKind::none) ? (y[k] - coeff * r[k]) : y[k];
            }
            if (c.steer_alpha != 0.0f) v += static_cast<double>(c.steer_alpha) * steer[k];
            ref_nw[static_cast<std::size_t>(i) * k_h + k] = v;
        }
        std::vector<const double*> states;
        std::vector<std::vector<double>> blk(c.nb);
        for (int b = 0; b < c.nb; ++b) {
            blk[b].assign(blocks[b].begin() + static_cast<std::ptrdiff_t>(i) * k_h,
                          blocks[b].begin() + static_cast<std::ptrdiff_t>(i + 1) * k_h);
            states.push_back(blk[b].data());
        }
        states.push_back(&ref_nw[static_cast<std::size_t>(i) * k_h]);
        for (int j = 0; j < c.q; ++j) {
            std::vector<double> mixv(k_h, 0.0);
            if (skip) {
                for (int k = 0; k < k_h; ++k) mixv[k] = ref_nw[static_cast<std::size_t>(i) * k_h + k];
            } else {
                const int ns = static_cast<int>(states.size());
                std::vector<double> rinv(ns), lg(ns);
                double mx = -1e300;
                for (int s = 0; s < ns; ++s) {
                    double ss = 0.0, dq_sum = 0.0;
                    for (int k = 0; k < k_h; ++k) {
                        ss += states[s][k] * states[s][k];
                        dq_sum += static_cast<double>(q[static_cast<std::size_t>(j) * k_h + k]) * states[s][k];
                    }
                    rinv[s] = 1.0 / std::sqrt(ss / k_h + 1e-6);
                    lg[s] = dq_sum * rinv[s] / 48.0;
                    mx = std::max(mx, lg[s]);
                }
                double den = 0.0;
                for (double& l : lg) {
                    l = std::exp(l - mx);
                    den += l;
                }
                for (int k = 0; k < k_h; ++k) {
                    double ssum = 0.0;
                    for (int s = 0; s < ns; ++s) ssum += (lg[s] / den) * states[s][k] * rinv[s];
                    mixv[k] = ssum;
                }
            }
            double ss = 0.0;
            for (double v : mixv) ss += v * v;
            const double ri = 1.0 / std::sqrt(ss / k_h + 1e-6);
            for (int k = 0; k < k_h; ++k) {
                const std::size_t o = (static_cast<std::size_t>(j) * m + i) * k_h + k;
                ref_f32[o] = mixv[k];
                ref_b[o] = mixv[k] * ri * nw[static_cast<std::size_t>(j) * k_h + k];
                ref_br[o] = rbf(ref_b[o]);
            }
        }
    }
    bool ok = true;
    if (c.partial) ok &= OracleCheck{"mix partial", 1e-5, 1e-5, 1.0}(dpart.download(), ref_nw);
    if (c.f32) ok &= OracleCheck{"mix f32", 1e-4, 1e-5, 1.0}(dof.download(), ref_f32);
    if (c.bf16) ok &= OracleCheck{"mix bf16", 1.0 / 128.0, 1e-5, 0.01}(bf16_download(dob), ref_b, &ref_br);
    if (c.side) {
        const auto gn = bf16_download(dnew16);
        const auto gc = bf16_download(dcopy16);
        const auto gb = bf16_download(dob);
        std::size_t bad = 0;
        for (int i = 0; i < m; ++i) {
            for (int k = 0; k < k_h; ++k) {
                if (gn[static_cast<std::size_t>(i) * 2 * k_h + k] != 0.0f) ++bad;
                if (copy_out && gc[static_cast<std::size_t>(i) * 2 * k_h + k] != gb[static_cast<std::size_t>(i) * k_h + k]) ++bad;
            }
        }
        const auto gd = dcdst.download();
        for (int i = 0; i < m; ++i) {
            for (int k = 0; k < 1024; ++k) {
                if (gd[static_cast<std::size_t>(i) * 1024 + k] != csrc[static_cast<std::size_t>(i) * 3 * k_h + 400 + k]) ++bad;
                if (gd[(static_cast<std::size_t>(m) + i) * 1024 + k] != csrc[static_cast<std::size_t>(i) * 3 * k_h + 4000 + k]) ++bad;
            }
        }
        ok &= (bad == 0);
    }
    return ok;
}

void set_gate_weights(dense::Gates& g, const DenseMat& wd, const DenseMat& wf,
                      const DenseMat& wg) {
    const weights::Dense wd_d = wd.desc();
    const weights::Dense wf_d = wf.desc();
    const weights::Dense wg_d = wg.desc();
    g.w_down = wd_d.data;
    g.w_forget = wf_d.data;
    g.w_gain = wg_d.data;
    g.w_down_scales = static_cast<const float*>(wd_d.scales);
    g.w_forget_scales = static_cast<const float*>(wf_d.scales);
    g.w_gain_scales = static_cast<const float*>(wg_d.scales);
    g.weight_format = wd_d.format;
}

bool test_gates(const GpuContext& ctx, Rng& rng, int g_cnt, int m, bool h_shared,
                int sms_override = 0, weights::DenseFormat fmt = weights::DenseFormat::bf16,
                bool force_coop = false) {
    const std::size_t n = static_cast<std::size_t>(g_cnt) * m * k_h;
    const std::vector<float> h = randn(rng, h_shared ? static_cast<std::size_t>(m) * k_h : n, 1.0);
    const std::vector<float> msg = randn(rng, n, 1.0);
    const DenseMat wd_m = make_dense(rng, g_cnt * 64, 2 * k_h, fmt, 0.02);
    const DenseMat wf_m = make_dense(rng, g_cnt * k_h, 64, fmt, 0.1);
    const DenseMat wg_m = make_dense(rng, g_cnt * k_h, 64, fmt, 0.1);
    const std::vector<float> nw = randn(rng, static_cast<std::size_t>(g_cnt) * k_h, 0.1, 1.0);

    DeviceArray<float> dh(h), dm(msg), dnw(nw), dof(n);
    DeviceArray<uint16_t> dob(n);
    gpu::Facts facts = ctx.facts;
    if (sms_override > 0) facts.sms = sms_override;
    gpu::Paths paths = ctx.paths;
    if (force_coop) paths.gates_router = gpu::GatesRouterPath::coop_grid;
    const dense::WorkspaceBytes wb = dense::workspace_bytes(facts, paths, 8);
    DeviceArray<uint8_t> scratch(wb.scratch_bytes);
    DeviceArray<uint32_t> counters(wb.counter_bytes / sizeof(uint32_t));
    CUDA_CHECK(cudaMemsetAsync(counters.get(), 0, counters.bytes(), ctx.stream.get()));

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
    args.workspace = {scratch.get(), scratch.bytes(), counters.get(), counters.bytes()};
    dense::gates(args, facts, paths, ctx.stream.get());
    ctx.sync();

    const auto got_gated = dof.download();
    std::vector<double> gated(n), gated_ref(n), out(n), outr(n);
    for (int g = 0; g < g_cnt; ++g) {
        for (int i = 0; i < m; ++i) {
            const float* hv = &h[((h_shared ? 0 : static_cast<std::size_t>(g)) * m + i) * k_h];
            const float* mv = &msg[(static_cast<std::size_t>(g) * m + i) * k_h];
            double sh = 0.0, sm = 0.0;
            for (int k = 0; k < k_h; ++k) {
                sh += static_cast<double>(hv[k]) * hv[k];
                sm += static_cast<double>(mv[k]) * mv[k];
            }
            const double rh = 1.0 / std::sqrt(sh / k_h + 1e-6);
            const double rm = 1.0 / std::sqrt(sm / k_h + 1e-6);
            std::vector<double> xs(2 * k_h), xs_lo(2 * k_h), xs_hi(2 * k_h);
            std::vector<double> gd(64), gd_lo(64), gd_hi(64);
            for (int k = 0; k < k_h; ++k) {
                xs[k] = rbf(hv[k] * rh);
                std::tie(xs_lo[k], xs_hi[k]) = bf16_tie_pair(hv[k] * rh);
                xs[k_h + k] = rbf(mv[k] * rm);
                std::tie(xs_lo[k_h + k], xs_hi[k_h + k]) = bf16_tie_pair(mv[k] * rm);
            }
            for (int d = 0; d < 64; ++d) {
                double s = 0.0, s_lo = 0.0, s_hi = 0.0;
                for (int k = 0; k < 2 * k_h; ++k) {
                    const double w = wd_m.ref_vals[(static_cast<std::size_t>(g) * 64 + d) * 2 * k_h + k];
                    s += w * xs[k];
                    s_lo += std::min(w * xs_lo[k], w * xs_hi[k]);
                    s_hi += std::max(w * xs_lo[k], w * xs_hi[k]);
                }
                gd[d] = rbf(s);
                gd_lo[d] = bf16_tie_pair(s_lo).first;
                gd_hi[d] = bf16_tie_pair(s_hi).second;
            }
            double ss = 0.0;
            for (int c = 0; c < k_h; ++c) {
                double df = 0.0, df_lo = 0.0, df_hi = 0.0;
                double dg = 0.0, dg_lo = 0.0, dg_hi = 0.0;
                for (int d = 0; d < 64; ++d) {
                    const double wfv = wf_m.ref_vals[(static_cast<std::size_t>(g) * k_h + c) * 64 + d];
                    const double wgv = wg_m.ref_vals[(static_cast<std::size_t>(g) * k_h + c) * 64 + d];
                    df += wfv * gd[d];
                    df_lo += std::min(wfv * gd_lo[d], wfv * gd_hi[d]);
                    df_hi += std::max(wfv * gd_lo[d], wfv * gd_hi[d]);
                    dg += wgv * gd[d];
                    dg_lo += std::min(wgv * gd_lo[d], wgv * gd_hi[d]);
                    dg_hi += std::max(wgv * gd_lo[d], wgv * gd_hi[d]);
                }
                const double v = (1.0 - std::tanh(df)) * hv[c] + std::tanh(dg) * mv[c];
                const double fh0 = (1.0 - std::tanh(df_lo)) * hv[c];
                const double fh1 = (1.0 - std::tanh(df_hi)) * hv[c];
                const double gm0 = std::tanh(dg_lo) * mv[c];
                const double gm1 = std::tanh(dg_hi) * mv[c];
                const double v_lo = std::min(fh0, fh1) + std::min(gm0, gm1);
                const double v_hi = std::max(fh0, fh1) + std::max(gm0, gm1);
                const std::size_t o = (static_cast<std::size_t>(g) * m + i) * k_h + c;
                gated[o] = v;
                gated_ref[o] = std::clamp(static_cast<double>(got_gated[o]), v_lo, v_hi);
                ss += v * v;
            }
            const double r = 1.0 / std::sqrt(ss / k_h + 1e-6);
            for (int c = 0; c < k_h; ++c) {
                const std::size_t o = (static_cast<std::size_t>(g) * m + i) * k_h + c;
                out[o] = gated[o] * r * nw[static_cast<std::size_t>(g) * k_h + c];
                outr[o] = rbf(out[o]);
            }
        }
    }
    char tag_g[96], tag_o[96];
    const auto fn = weights::name_of(fmt);
    std::snprintf(tag_g, sizeof(tag_g), "gates gated g=%d m=%d %.*s%s", g_cnt, m,
                  static_cast<int>(fn.size()), fn.data(), force_coop ? " coop" : "");
    std::snprintf(tag_o, sizeof(tag_o), "gates out g=%d m=%d %.*s%s", g_cnt, m,
                  static_cast<int>(fn.size()), fn.data(), force_coop ? " coop" : "");
    bool ok = OracleCheck{tag_g, 2e-3, 2e-3, 1.0}(got_gated, gated_ref);
    ok &= OracleCheck{tag_o, 1.0 / 64.0, 4e-3, 0.05}(bf16_download(dob), out, &outr);
    return ok;
}

bool test_router_non_coop(const GpuContext& ctx, Rng& rng, int m, bool ties) {
    std::vector<float> w = randn_bf16(rng, static_cast<std::size_t>(seppia::models::inkling2::k_experts) * k_h, 0.02);
    std::vector<float> bias = randn(rng, seppia::models::inkling2::k_experts, 0.1);
    if (ties) {
        const int groups[2][4] = {{5, 40, 41, 127}, {0, 63, 64, 100}};
        for (int g = 0; g < 2; ++g) {
            for (int k = 1; k < 4; ++k) {
                std::copy_n(&w[static_cast<std::size_t>(groups[g][0]) * k_h], k_h,
                             &w[static_cast<std::size_t>(groups[g][k]) * k_h]);
                bias[groups[g][k]] = bias[groups[g][0]];
            }
        }
        for (int k = 0; k < 4; ++k) bias[groups[0][k]] = 2.0f;
        bias[50] = 2.5f;
        for (int k = 0; k < 4; ++k) bias[groups[1][k]] = 1.5f;
    }
    const std::vector<float> x = randn_bf16(rng, static_cast<std::size_t>(m) * k_h, 1.0);
    DeviceArray<uint16_t> dx(to_bf16(x)), dw(to_bf16(w));
    DeviceArray<float> db(bias), wts(static_cast<std::size_t>(m) * seppia::models::inkling2::k_top_k);
    DeviceArray<int32_t> idx(static_cast<std::size_t>(m) * seppia::models::inkling2::k_top_k);

    gpu::Paths non_coop_paths = ctx.paths;
    non_coop_paths.gates_router = gpu::GatesRouterPath::non_coop;
    const dense::WorkspaceBytes wb = dense::workspace_bytes(ctx.facts, non_coop_paths, 8);
    DeviceArray<uint8_t> scratch(wb.scratch_bytes);
    DeviceArray<uint32_t> counters(wb.counter_bytes / sizeof(uint32_t));

    dense::Router args{};
    args.x_bf16 = dx.get();
    args.m = m;
    args.w_bf16 = dw.get();
    args.bias = db.get();
    args.idx = idx.get();
    args.wts = wts.get();
    args.workspace = {scratch.get(), scratch.bytes(), counters.get(), counters.bytes()};
    dense::router(args, ctx.facts, non_coop_paths, ctx.stream.get());
    ctx.sync();

    const auto gi = idx.download();
    const auto gw = wts.download();
    bool ok = true;
    std::vector<double> rw(gw.size());
    for (int i = 0; i < m; ++i) {
        std::vector<double> s(seppia::models::inkling2::k_experts), v(seppia::models::inkling2::k_experts);
        for (int e = 0; e < seppia::models::inkling2::k_experts; ++e) {
            double l = 0.0;
            for (int k = 0; k < k_h; ++k) {
                l += static_cast<double>(w[static_cast<std::size_t>(e) * k_h + k]) *
                     x[static_cast<std::size_t>(i) * k_h + k];
            }
            s[e] = 1.0 / (1.0 + std::exp(-l));
            v[e] = s[e] + bias[e];
        }
        std::vector<int> order(seppia::models::inkling2::k_experts);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return v[a] > v[b]; });
        double sum = 0.0;
        for (int k = 0; k < seppia::models::inkling2::k_top_k; ++k) sum += s[order[k]];
        for (int k = 0; k < seppia::models::inkling2::k_top_k; ++k) {
            if (gi[static_cast<std::size_t>(i) * seppia::models::inkling2::k_top_k + k] != order[k]) ok = false;
            rw[static_cast<std::size_t>(i) * seppia::models::inkling2::k_top_k + k] = s[order[k]] / (sum + 1e-20) * 8.0;
        }
    }
    std::printf("%s router non_coop M=%d%s: ids %s\n", ok ? "PASS" : "FAIL", m,
                ties ? " ties" : "", ok ? "match" : "differ");
    return OracleCheck{"router weights", 1e-5, 1e-6, 1.0}(gw, rw) && ok;
}

struct DenseTestWs {
    gpu::Facts facts;
    gpu::Paths paths;
    DeviceArray<uint8_t> scratch;
    DeviceArray<uint32_t> counters;

    DenseTestWs(const GpuContext& ctx, int sms_override = 0, bool force_non_coop = true)
        : facts(ctx.facts), paths(ctx.paths), scratch(1), counters(1) {
        if (sms_override > 0) facts.sms = sms_override;
        if (force_non_coop) paths.gates_router = gpu::GatesRouterPath::non_coop;
        const dense::WorkspaceBytes wb = dense::workspace_bytes(facts, paths, 8);
        scratch = DeviceArray<uint8_t>(wb.scratch_bytes);
        counters = DeviceArray<uint32_t>(wb.counter_bytes / sizeof(uint32_t));
        CUDA_CHECK(cudaMemsetAsync(counters.get(), 0, counters.bytes(), ctx.stream.get()));
    }

    dense::Workspace view() {
        return {scratch.get(), scratch.bytes(), counters.get(), counters.bytes()};
    }
};

struct MixBlockTable {
    std::vector<DeviceArray<float>> blocks;
    DeviceArray<uint64_t> table;

    MixBlockTable(Rng& rng, int nb, std::size_t n) : table(1) {
        std::vector<uint64_t> ptrs(static_cast<std::size_t>(nb));
        blocks.reserve(static_cast<std::size_t>(nb));
        for (int i = 0; i < nb; ++i) {
            blocks.emplace_back(randn(rng, n, 1.0));
            const float* p = blocks.back().get();
            std::memcpy(&ptrs[static_cast<std::size_t>(i)], &p, sizeof(p));
        }
        table = DeviceArray<uint64_t>(ptrs);
    }

    const float* const* ptr() const {
        return reinterpret_cast<const float* const*>(table.get());
    }
};

bool check_router_parity(const char* what, const DeviceArray<int32_t>& idx_ref,
                         const DeviceArray<int32_t>& idx_got, const DeviceArray<float>& wts_ref,
                         const DeviceArray<float>& wts_got, double tol_rel, double tol_abs) {
    const auto ir = idx_ref.download();
    const auto ig = idx_got.download();
    const auto wr = wts_ref.download();
    const auto wg = wts_got.download();
    const std::vector<double> wr_d(wr.begin(), wr.end());
    const bool ids_ok = (ir == ig);
    std::printf("%s %s: ids %s\n", ids_ok ? "PASS" : "FAIL", what, ids_ok ? "match" : "differ");
    return ids_ok && OracleCheck{what, tol_rel, tol_abs, 1.0}(wg, wr_d);
}

bool test_proj_conv(const GpuContext& ctx, Rng& rng, int m, weights::DenseFormat fmt,
                    int sms_override = 0) {
    constexpr int k_in = 3072;
    const DenseMat w = make_dense(rng, k_h, k_in, fmt, 0.03);
    const std::vector<float> x = randn_bf16(rng, static_cast<std::size_t>(m) * k_in, 1.0);
    const std::vector<float> cw = randn(rng, static_cast<std::size_t>(k_h) * 4, 0.2);
    const std::vector<float> st0 = randn(rng, static_cast<std::size_t>(3) * k_h, 0.5);

    DeviceArray<uint16_t> dx(to_bf16(x));
    DeviceArray<float> dcw(cw), dst(st0), dout(static_cast<std::size_t>(m) * k_h),
        dhist(static_cast<std::size_t>(m) * k_h);

    gpu::Facts facts = ctx.facts;
    if (sms_override > 0) facts.sms = sms_override;
    dense::proj_conv(dx.get(), m, w.desc(), dcw.get(), dst.get(), dout.get(), dhist.get(), facts,
                     ctx.paths, ctx.stream.get());
    ctx.sync();

    const auto got_out = dout.download();
    const auto got_st = dst.download();
    std::vector<double> ref_out(static_cast<std::size_t>(m) * k_h);
    std::vector<double> ref_st(static_cast<std::size_t>(3) * k_h);
    const double inv_sqrt5 = 1.0 / std::sqrt(5.0);
    for (int c = 0; c < k_h; ++c) {
        std::vector<double> ext(static_cast<std::size_t>(m) + 3);
        for (int j = 0; j < 3; ++j) ext[static_cast<std::size_t>(j)] = st0[static_cast<std::size_t>(j) * k_h + c];
        for (int i = 0; i < m; ++i) {
            ext[static_cast<std::size_t>(3 + i)] = rbf(w.dot(c, &x[static_cast<std::size_t>(i) * k_in]));
        }
        const double w0 = cw[static_cast<std::size_t>(c) * 4 + 0];
        const double w1 = cw[static_cast<std::size_t>(c) * 4 + 1];
        const double w2 = cw[static_cast<std::size_t>(c) * 4 + 2];
        const double w3 = cw[static_cast<std::size_t>(c) * 4 + 3];
        for (int i = 0; i < m; ++i) {
            const double v0 = ext[static_cast<std::size_t>(3 + i)];
            const double s = w0 * ext[static_cast<std::size_t>(i)] +
                             w1 * ext[static_cast<std::size_t>(i + 1)] +
                             w2 * ext[static_cast<std::size_t>(i + 2)] + w3 * v0;
            ref_out[static_cast<std::size_t>(i) * k_h + c] = (s + v0) * inv_sqrt5;
        }
        for (int j = 0; j < 3; ++j) {
            ref_st[static_cast<std::size_t>(j) * k_h + c] = ext[static_cast<std::size_t>(m + j)];
        }
    }
    char what[96];
    std::snprintf(what, sizeof(what), "proj_conv M=%d sms=%d %.*s", m, facts.sms,
                  static_cast<int>(weights::name_of(fmt).size()), weights::name_of(fmt).data());
    return OracleCheck{what, 1.0 / 32.0, 4e-3, 0.05}(got_out, ref_out) &&
           OracleCheck{"proj_conv state", 1.0 / 32.0, 4e-3, 0.05}(got_st, ref_st);
}

bool test_mix_router_fused(const GpuContext& ctx, Rng& rng, int m, int nb, int sms_override = 0) {
    const std::size_t n = static_cast<std::size_t>(m) * k_h;
    const MixBlockTable tbl(rng, nb, n);
    DeviceArray<float> dbase(randn(rng, n, 1.0)), dwrite(randn(rng, n, 0.7));
    DeviceArray<float> dq(randn(rng, k_h, 0.05)), dnw(randn(rng, k_h, 0.1, 1.0));
    DeviceArray<uint16_t> dw(to_bf16(randn_bf16(
        rng, static_cast<std::size_t>(seppia::models::inkling2::k_experts) * k_h, 0.02)));
    DeviceArray<float> dbias(randn(rng, seppia::models::inkling2::k_experts, 0.1));
    DeviceArray<uint16_t> out_ref(n), out_got(n);
    DeviceArray<int32_t> idx_ref(static_cast<std::size_t>(m) * 8),
        idx_got(static_cast<std::size_t>(m) * 8);
    DeviceArray<float> wts_ref(static_cast<std::size_t>(m) * 8),
        wts_got(static_cast<std::size_t>(m) * 8);

    DenseTestWs ws(ctx, sms_override);
    dense::Mix ma{};
    ma.blocks = tbl.ptr();
    ma.nblocks = nb;
    ma.base = dbase.get();
    ma.write = dwrite.get();
    ma.queries = dq.get();
    ma.queries_count = 1;
    ma.norm_w = dnw.get();
    ma.out_bf16 = out_ref.get();
    ma.m = m;

    dense::Router rt{};
    rt.x_bf16 = out_ref.get();
    rt.m = m;
    rt.w_bf16 = dw.get();
    rt.bias = dbias.get();
    rt.idx = idx_ref.get();
    rt.wts = wts_ref.get();
    rt.workspace = ws.view();

    dense::mix(ma, ws.paths, ctx.stream.get());
    dense::router(rt, ws.facts, ws.paths, ctx.stream.get());

    ma.out_bf16 = out_got.get();
    rt.x_bf16 = out_got.get();
    rt.idx = idx_got.get();
    rt.wts = wts_got.get();
    dense::mix_router(ma, rt, ws.facts, ws.paths, ctx.stream.get());
    ctx.sync();

    char what[96];
    std::snprintf(what, sizeof(what), "mix_router M=%d nb=%d sms=%d", m, nb, ws.facts.sms);
    return check_router_parity(what, idx_ref, idx_got, wts_ref, wts_got, 1e-4, 1e-5);
}

bool test_mix_gate_router_fused(const GpuContext& ctx, Rng& rng, int m, int nb,
                                int sms_override = 0,
                                weights::DenseFormat fmt = weights::DenseFormat::bf16) {
    const std::size_t n = static_cast<std::size_t>(m) * k_h;
    const MixBlockTable tbl(rng, nb, n);
    DeviceArray<float> dbase(randn(rng, n, 1.0)), dwrite(randn(rng, n, 0.7)),
        dmsg(randn(rng, n, 1.0));
    DeviceArray<float> dq(randn(rng, k_h, 0.05)), dnw(randn(rng, k_h, 0.1, 1.0));
    const DenseMat wd_m = make_dense(rng, 64, 2 * k_h, fmt, 0.02);
    const DenseMat wf_m = make_dense(rng, k_h, 64, fmt, 0.1);
    const DenseMat wg_m = make_dense(rng, k_h, 64, fmt, 0.1);
    DeviceArray<uint16_t> drw(to_bf16(randn_bf16(
        rng, static_cast<std::size_t>(seppia::models::inkling2::k_experts) * k_h, 0.02)));
    DeviceArray<float> dbias(randn(rng, seppia::models::inkling2::k_experts, 0.1));
    DeviceArray<float> mix_ref(n), mix_got(n);
    DeviceArray<uint16_t> xm_ref(n), xm_got(n);
    DeviceArray<int32_t> idx_ref(static_cast<std::size_t>(m) * 8),
        idx_got(static_cast<std::size_t>(m) * 8);
    DeviceArray<float> wts_ref(static_cast<std::size_t>(m) * 8),
        wts_got(static_cast<std::size_t>(m) * 8);

    DenseTestWs ws(ctx, sms_override);
    dense::Mix ma{};
    ma.blocks = tbl.ptr();
    ma.nblocks = nb;
    ma.base = dbase.get();
    ma.write = dwrite.get();
    ma.queries = dq.get();
    ma.queries_count = 1;
    ma.out_f32 = mix_ref.get();
    ma.m = m;

    dense::Gates ga{};
    ga.h = mix_ref.get();
    ga.msg = dmsg.get();
    ga.num_gates = 1;
    ga.m = m;
    set_gate_weights(ga, wd_m, wf_m, wg_m);
    ga.norm_w = dnw.get();
    ga.out_bf16 = xm_ref.get();
    ga.workspace = ws.view();

    dense::Router rt{};
    rt.x_bf16 = xm_ref.get();
    rt.m = m;
    rt.w_bf16 = drw.get();
    rt.bias = dbias.get();
    rt.idx = idx_ref.get();
    rt.wts = wts_ref.get();
    rt.workspace = ga.workspace;

    dense::mix(ma, ws.paths, ctx.stream.get());
    dense::gates(ga, ws.facts, ws.paths, ctx.stream.get());
    dense::router(rt, ws.facts, ws.paths, ctx.stream.get());

    ma.out_f32 = mix_got.get();
    ga.h = mix_got.get();
    ga.out_bf16 = xm_got.get();
    rt.x_bf16 = xm_got.get();
    rt.idx = idx_got.get();
    rt.wts = wts_got.get();
    dense::mix_gate_router(ma, ga, rt, ws.facts, ws.paths, ctx.stream.get());
    ctx.sync();

    const auto xr = bf16_download(xm_ref);
    const std::vector<double> xr_d(xr.begin(), xr.end());
    const auto fn = weights::name_of(fmt);
    char what[96];
    std::snprintf(what, sizeof(what), "mix_gate_router M=%d nb=%d sms=%d %.*s", m, nb, ws.facts.sms,
                  static_cast<int>(fn.size()), fn.data());
    return OracleCheck{what, 1.0 / 64.0, 4e-3, 0.05}(bf16_download(xm_got), xr_d) &&
           check_router_parity(what, idx_ref, idx_got, wts_ref, wts_got, 1e-3, 1e-4);
}

bool test_mix_pair_gates_fused(const GpuContext& ctx, Rng& rng, int m, int nb, int q_cnt,
                               weights::DenseFormat fmt = weights::DenseFormat::bf16) {
    const std::size_t n = static_cast<std::size_t>(m) * k_h;
    const MixBlockTable tbl(rng, nb, n);
    const MixBlockTable mtbl(rng, 1, n);
    DeviceArray<float> dbase(randn(rng, n, 1.0)), dwrite(randn(rng, n, 0.7)),
        dmbase(randn(rng, n, 1.0));
    DeviceArray<float> dq(randn(rng, static_cast<std::size_t>(q_cnt) * k_h, 0.05)),
        dmq(randn(rng, std::size_t{4} * k_h, 0.05)),
        dnw(randn(rng, std::size_t{3} * k_h, 0.1, 1.0));
    const DenseMat wd_m = make_dense(rng, 3 * 64, 2 * k_h, fmt, 0.02);
    const DenseMat wf_m = make_dense(rng, 3 * k_h, 64, fmt, 0.1);
    const DenseMat wg_m = make_dense(rng, 3 * k_h, 64, fmt, 0.1);
    DeviceArray<float> h_ref(static_cast<std::size_t>(q_cnt) * n),
        h_got(static_cast<std::size_t>(q_cnt) * n);
    DeviceArray<float> msg_ref(std::size_t{4} * n), msg_got(std::size_t{4} * n);
    DeviceArray<uint16_t> out_ref(std::size_t{3} * n), out_got(std::size_t{3} * n);

    DenseTestWs ws(ctx);
    dense::Mix ma{};
    ma.blocks = tbl.ptr();
    ma.nblocks = nb;
    ma.base = dbase.get();
    ma.write = dwrite.get();
    ma.queries = dq.get();
    ma.queries_count = q_cnt;
    ma.out_f32 = h_ref.get();
    ma.m = m;

    dense::Mix mb{};
    mb.blocks = mtbl.ptr();
    mb.nblocks = 1;
    mb.base = dmbase.get();
    mb.queries = dmq.get();
    mb.queries_count = 4;
    mb.out_f32 = msg_ref.get();
    mb.m = m;

    dense::Gates ga{};
    ga.h = h_ref.get();
    ga.h_shared = (q_cnt == 1);
    ga.msg = msg_ref.get();
    ga.num_gates = 3;
    ga.m = m;
    set_gate_weights(ga, wd_m, wf_m, wg_m);
    ga.norm_w = dnw.get();
    ga.out_bf16 = out_ref.get();
    ga.workspace = ws.view();

    dense::mix_pair(ma, mb, ws.paths, ctx.stream.get());
    dense::gates(ga, ws.facts, ws.paths, ctx.stream.get());

    ma.out_f32 = h_got.get();
    mb.out_f32 = msg_got.get();
    ga.h = h_got.get();
    ga.msg = msg_got.get();
    ga.out_bf16 = out_got.get();
    dense::mix_pair_gates(ma, mb, ga, ws.facts, ws.paths, ctx.stream.get());
    ctx.sync();

    const auto xr = bf16_download(out_ref);
    const std::vector<double> xr_d(xr.begin(), xr.end());
    const auto fn = weights::name_of(fmt);
    char what[96];
    std::snprintf(what, sizeof(what), "mix_pair_gates M=%d nb=%d q=%d %.*s", m, nb, q_cnt,
                  static_cast<int>(fn.size()), fn.data());
    return OracleCheck{what, 1.0 / 64.0, 4e-3, 0.05}(bf16_download(out_got), xr_d);
}

bool test_router_softmax(const GpuContext& ctx, Rng& rng, int m, int hidden, int experts, int top_k,
                         bool ties) {
    std::vector<float> x = randn_bf16(rng, static_cast<std::size_t>(m) * hidden, 0.5);
    std::vector<float> w = randn_bf16(rng, static_cast<std::size_t>(experts) * hidden, 0.05);
    if (ties) {
        std::fill(x.begin(), x.end(), 1.0f);
        std::fill(w.begin(), w.end(), 0.0f);
        const int tie_ids[] = {0, 7, 31, 32, 33, 64, 128, 191, 255};
        for (int e : tie_ids) {
            if (e < experts) w[static_cast<std::size_t>(e) * hidden] = 2.0f;
        }
    }
    DeviceArray<uint16_t> dx(to_bf16(x)), dw(to_bf16(w));
    DeviceArray<float> wts(static_cast<std::size_t>(m) * top_k);
    DeviceArray<int32_t> idx(static_cast<std::size_t>(m) * top_k);

    const dense::WorkspaceBytes wb = dense::workspace_bytes(ctx.facts, ctx.paths, m, experts);
    const std::size_t scratch_bytes =
        std::max(wb.scratch_bytes, static_cast<std::size_t>(m) * experts * sizeof(float));
    DeviceArray<uint8_t> scratch(scratch_bytes);

    dense::Router args{};
    args.x_bf16 = dx.get();
    args.m = m;
    args.w_bf16 = dw.get();
    args.bias = nullptr;
    args.idx = idx.get();
    args.wts = wts.get();
    args.hidden = hidden;
    args.experts = experts;
    args.top_k = top_k;
    args.use_softmax = true;
    args.workspace = {scratch.get(), scratch.bytes(), nullptr, 0};
    dense::router(args, ctx.facts, ctx.paths, ctx.stream.get());
    ctx.sync();

    const auto gi = idx.download();
    const auto gw = wts.download();
    bool ok = true;
    std::vector<double> rw(gw.size());
    for (int i = 0; i < m; ++i) {
        std::vector<double> logits(experts);
        double max_l = -std::numeric_limits<double>::infinity();
        for (int e = 0; e < experts; ++e) {
            double l = 0.0;
            for (int k = 0; k < hidden; ++k) {
                l += static_cast<double>(w[static_cast<std::size_t>(e) * hidden + k]) *
                     x[static_cast<std::size_t>(i) * hidden + k];
            }
            logits[e] = l;
            if (l > max_l) max_l = l;
        }
        std::vector<double> p(experts);
        double sum_p = 0.0;
        for (int e = 0; e < experts; ++e) {
            p[e] = std::exp(logits[e] - max_l);
            sum_p += p[e];
        }
        for (int e = 0; e < experts; ++e) p[e] /= sum_p;
        std::vector<int> order(experts);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return p[a] > p[b]; });
        double top_sum = 0.0;
        for (int r = 0; r < top_k; ++r) top_sum += p[order[r]];
        for (int r = 0; r < top_k; ++r) {
            const std::size_t off = static_cast<std::size_t>(i) * top_k + r;
            if (gi[off] != order[r]) ok = false;
            rw[off] = p[order[r]] / top_sum;
        }
    }
    char what[96];
    std::snprintf(what, sizeof(what), "router softmax M=%d E=%d K=%d topk=%d%s", m, experts, hidden,
                  top_k, ties ? " ties" : "");
    std::printf("%s %s: ids %s\n", ok ? "PASS" : "FAIL", what, ok ? "match" : "differ");
    return OracleCheck{what, 1e-4, 1e-5, 1.0}(gw, rw) && ok;
}

bool test_router_softmax_nonfinite(const GpuContext& ctx) {
    struct Case {
        int experts;
        int top_k;
    };
    const Case cases[] = {{128, 8}, {128, 12}, {320, 8}};
    const int m = 2;
    const int hidden = 64;
    bool ok = true;
    for (const Case& tc : cases) {
        std::vector<uint16_t> hx(static_cast<std::size_t>(m) * hidden);
        std::fill_n(hx.begin(), hidden, uint16_t{0x7FC0u});
        std::fill_n(hx.begin() + hidden, hidden, uint16_t{0x7F80u});
        std::vector<uint16_t> hw(static_cast<std::size_t>(tc.experts) * hidden, uint16_t{0x3F80u});
        DeviceArray<uint16_t> dx(hx), dw(hw);
        DeviceArray<int32_t> idx(static_cast<std::size_t>(m) * tc.top_k);
        DeviceArray<float> wts(static_cast<std::size_t>(m) * tc.top_k);

        const dense::WorkspaceBytes wb = dense::workspace_bytes(ctx.facts, ctx.paths, m, tc.experts);
        const std::size_t scratch_bytes =
            std::max(wb.scratch_bytes, static_cast<std::size_t>(m) * tc.experts * sizeof(float));
        DeviceArray<uint8_t> scratch(scratch_bytes);

        dense::Router args{};
        args.x_bf16 = dx.get();
        args.m = m;
        args.w_bf16 = dw.get();
        args.bias = nullptr;
        args.idx = idx.get();
        args.wts = wts.get();
        args.hidden = hidden;
        args.experts = tc.experts;
        args.top_k = tc.top_k;
        args.use_softmax = true;
        args.workspace = {scratch.get(), scratch.bytes(), nullptr, 0};
        dense::router(args, ctx.facts, ctx.paths, ctx.stream.get());
        const cudaError_t err = cudaStreamSynchronize(ctx.stream.get());
        SEPPIA_TEST_EQ(err, cudaSuccess);

        const auto gi = idx.download();
        const auto gw = wts.download();
        bool case_ok = true;
        for (int i = 0; i < m; ++i) {
            std::vector<uint8_t> seen(tc.experts, 0);
            for (int r = 0; r < tc.top_k; ++r) {
                const std::size_t off = static_cast<std::size_t>(i) * tc.top_k + r;
                const int32_t id = gi[off];
                const float w = gw[off];
                if (id < 0 || id >= tc.experts || seen[id] != 0) {
                    case_ok = false;
                } else {
                    seen[id] = 1;
                }
                if (!std::isfinite(w) || w < 0.0f) case_ok = false;
            }
        }
        std::printf("%s router softmax nonfinite E=%d K=%d\n", case_ok ? "PASS" : "FAIL",
                    tc.experts, tc.top_k);
        ok &= case_ok;
    }
    {
        constexpr int k_fused_m = 4;
        constexpr int k_fused_h = 2048;
        constexpr int k_fused_e = 256;
        constexpr int k_fused_k = 8;
        std::vector<uint16_t> hx(static_cast<std::size_t>(k_fused_m) * k_fused_h, uint16_t{0x3F80u});
        std::fill_n(hx.begin() + 0 * k_fused_h, k_fused_h, uint16_t{0x7FC0u});
        std::fill_n(hx.begin() + 1 * k_fused_h, k_fused_h, uint16_t{0x7F80u});
        std::fill_n(hx.begin() + 2 * k_fused_h, k_fused_h, uint16_t{0xFF80u});
        std::vector<uint16_t> hw(static_cast<std::size_t>(k_fused_e) * k_fused_h, uint16_t{0x3F80u});
        DeviceArray<uint16_t> dx(hx), dw(hw);
        DeviceArray<int32_t> idx(static_cast<std::size_t>(k_fused_m) * k_fused_k);
        DeviceArray<float> wts(static_cast<std::size_t>(k_fused_m) * k_fused_k);
        const dense::WorkspaceBytes wb =
            dense::workspace_bytes(ctx.facts, ctx.paths, k_fused_m, k_fused_e);
        DeviceArray<uint8_t> scratch(std::max(
            wb.scratch_bytes, static_cast<std::size_t>(k_fused_m) * k_fused_e * sizeof(float)));
        DeviceArray<uint32_t> cnt(std::max<std::size_t>(wb.counter_bytes / sizeof(uint32_t), 16));

        dense::Router args{};
        args.x_bf16 = dx.get();
        args.m = k_fused_m;
        args.w_bf16 = dw.get();
        args.idx = idx.get();
        args.wts = wts.get();
        args.hidden = k_fused_h;
        args.experts = k_fused_e;
        args.top_k = k_fused_k;
        args.use_softmax = true;
        args.workspace = {scratch.get(), scratch.bytes(), cnt.get(), cnt.bytes()};
        dense::router(args, ctx.facts, ctx.paths, ctx.stream.get());
        ctx.sync();

        const auto gi = idx.download();
        const auto gw = wts.download();
        bool fused_ok = true;
        for (int i = 0; i < k_fused_m; ++i) {
            std::vector<uint8_t> seen(k_fused_e, 0);
            for (int r = 0; r < k_fused_k; ++r) {
                const std::size_t off = static_cast<std::size_t>(i) * k_fused_k + r;
                const int32_t id = gi[off];
                const float w = gw[off];
                if (id < 0 || id >= k_fused_e || seen[id] != 0) fused_ok = false;
                else seen[id] = 1;
                if (!std::isfinite(w) || w < 0.0f) fused_ok = false;
            }
        }
        for (int r = 0; r < k_fused_k; ++r) {
            const std::size_t off = static_cast<std::size_t>(3) * k_fused_k + r;
            if (gi[off] != r || std::fabs(gw[off] - 0.125f) > 1e-5f) fused_ok = false;
        }
        std::printf("%s router softmax fused 256 nonfinite+tie\n", fused_ok ? "PASS" : "FAIL");
        ok &= fused_ok;
    }
    return ok;
}

DenseMat make_q8_split_dense(Rng& rng, int rows, int cols, double sd) {
    DenseMat m;
    m.rows = rows;
    m.cols = cols;
    m.fmt = weights::DenseFormat::q8_0;
    m.ref_vals.resize(static_cast<std::size_t>(rows) * cols);
    const std::size_t n_blk = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / 32);
    std::vector<uint8_t> qs(static_cast<std::size_t>(rows) * cols);
    std::vector<uint8_t> ds(n_blk * 2);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < cols / 32; ++b) {
            const std::size_t gb = static_cast<std::size_t>(r) * (cols / 32) + b;
            const uint16_t dh = f32_to_f16(static_cast<float>(sd / 64.0 * rng.uniform(0.5, 1.5)));
            const float df = f16_to_f32(dh);
            std::memcpy(ds.data() + gb * 2, &dh, 2);
            for (int j = 0; j < 32; ++j) {
                const int8_t q = static_cast<int8_t>(static_cast<int>(rng.next() % 255) - 127);
                qs[gb * 32 + j] = static_cast<uint8_t>(q);
                m.ref_vals[static_cast<std::size_t>(r) * cols + b * 32 + j] =
                    static_cast<double>(q) * static_cast<double>(df);
            }
        }
    }
    m.data.emplace(qs);
    m.scales.emplace(ds);
    return m;
}

bool test_q8_split_plane(const GpuContext& ctx, Rng& rng, int m, int rows, int k) {
    const DenseMat w = make_q8_split_dense(rng, rows, k, 0.04);
    const std::vector<float> x = randn_bf16(rng, static_cast<std::size_t>(m) * k, 1.0);
    DeviceArray<uint16_t> dx(to_bf16(x));
    DeviceArray<uint16_t> out_bf16(static_cast<std::size_t>(m) * rows);

    dense::gemv_bf16(dx.get(), m, k, w.desc(), out_bf16.get(), ctx.facts, ctx.paths,
                     ctx.stream.get());
    ctx.sync();
    const auto got = bf16_download(out_bf16);
    std::vector<double> ref(got.size());
    for (int i = 0; i < m; ++i) {
        for (int r = 0; r < rows; ++r) {
            ref[static_cast<std::size_t>(i) * rows + r] =
                w.dot(r, &x[static_cast<std::size_t>(i) * k]);
        }
    }
    char what[96];
    std::snprintf(what, sizeof(what), "q8_0 split-plane M=%d [%d,%d]", m, rows, k);
    bool ok = true;
    if (got.size() >= 8) {
        ok &= check_dp4a_parity(what, got, ref);
    } else {
        const auto raw_qs = w.data->download();
        const auto raw_ds = w.scales->download();
        const std::size_t n_blk =
            static_cast<std::size_t>(rows) * static_cast<std::size_t>(k / 32);
        std::vector<uint8_t> packed(n_blk * 34);
        for (std::size_t b = 0; b < n_blk; ++b) {
            std::memcpy(packed.data() + b * 34, raw_ds.data() + b * 2, 2);
            std::memcpy(packed.data() + b * 34 + 2, raw_qs.data() + b * 32, 32);
        }
        DeviceArray<uint8_t> d_raw(packed);
        weights::Dense w_raw{d_raw.get(), nullptr, nullptr, nullptr, rows, k, 0,
                             weights::DenseFormat::q8_0};
        DeviceArray<uint16_t> out_raw(static_cast<std::size_t>(m) * rows);
        dense::gemv_bf16(dx.get(), m, k, w_raw, out_raw.get(), ctx.facts, ctx.paths,
                         ctx.stream.get());
        ctx.sync();
        const auto got_raw = bf16_download(out_raw);
        std::vector<double> raw_d(got_raw.begin(), got_raw.end());
        ok &= OracleCheck{what, 1.0 / 128.0, 1e-4, 1.0}(got, raw_d);
    }

    if (m == 1 && rows <= 256) {
        DeviceArray<uint16_t> dq_out(static_cast<std::size_t>(rows) * k);
        dense::dequant_rows(w.desc(), dq_out.get(), ctx.stream.get());
        ctx.sync();
        const auto dq = bf16_download(dq_out);
        std::vector<double> rnd(dq.size());
        for (std::size_t i = 0; i < rnd.size(); ++i) rnd[i] = rbf(w.ref_vals[i]);
        ok &= OracleCheck{"q8_0 split dequant_rows", 1.0 / 128.0, 1e-5, 0.01}(dq, w.ref_vals, &rnd);
    }
    return ok;
}

bool test_router_softmax_fused(const GpuContext& ctx, Rng& rng, int m, bool ties, bool with_extra) {
    constexpr int k_hidden = 2048;
    constexpr int k_experts = 256;
    constexpr int k_topk = 8;
    std::vector<float> x = randn_bf16(rng, static_cast<std::size_t>(m) * k_hidden, 0.5);
    std::vector<float> w = randn_bf16(rng, static_cast<std::size_t>(k_experts) * k_hidden, 0.05);
    std::vector<float> ew = randn_bf16(rng, static_cast<std::size_t>(k_hidden), 0.05);
    if (ties) {
        std::fill(x.begin(), x.end(), 1.0f);
        std::fill(w.begin(), w.end(), 0.0f);
        const int tie_ids[] = {0, 7, 31, 32, 33, 64, 128, 191, 255};
        for (int e : tie_ids) w[static_cast<std::size_t>(e) * k_hidden] = 2.0f;
    }
    DeviceArray<uint16_t> dx(to_bf16(x)), dw(to_bf16(w)), dew(to_bf16(ew));
    DeviceArray<uint16_t> dex(static_cast<std::size_t>(m));
    DeviceArray<float> wts(static_cast<std::size_t>(m) * k_topk);
    DeviceArray<int32_t> idx(static_cast<std::size_t>(m) * k_topk);

    const dense::WorkspaceBytes wb = dense::workspace_bytes(ctx.facts, ctx.paths, m, k_experts);
    DeviceArray<uint8_t> scratch(wb.scratch_bytes);
    DeviceArray<uint32_t> counters(wb.counter_bytes / sizeof(uint32_t));
    CUDA_CHECK(cudaMemsetAsync(counters.get(), 0, counters.bytes(), ctx.stream.get()));

    dense::Router args{};
    args.x_bf16 = dx.get();
    args.m = m;
    args.w_bf16 = dw.get();
    args.bias = nullptr;
    args.idx = idx.get();
    args.wts = wts.get();
    args.hidden = k_hidden;
    args.experts = k_experts;
    args.top_k = k_topk;
    args.use_softmax = true;
    args.workspace = {scratch.get(), scratch.bytes(), counters.get(), counters.bytes()};
    if (with_extra) {
        args.extra_row_w_bf16 = dew.get();
        args.extra_row_out_bf16 = dex.get();
    }
    dense::router(args, ctx.facts, ctx.paths, ctx.stream.get());
    dense::router(args, ctx.facts, ctx.paths, ctx.stream.get());
    ctx.sync();

    const auto gi = idx.download();
    const auto gw = wts.download();
    bool ok = true;
    std::vector<double> rw(gw.size());
    for (int i = 0; i < m; ++i) {
        std::vector<double> logits(k_experts);
        double max_l = -std::numeric_limits<double>::infinity();
        for (int e = 0; e < k_experts; ++e) {
            double l = 0.0;
            for (int k = 0; k < k_hidden; ++k) {
                l += static_cast<double>(w[static_cast<std::size_t>(e) * k_hidden + k]) *
                     x[static_cast<std::size_t>(i) * k_hidden + k];
            }
            logits[e] = l;
            if (l > max_l) max_l = l;
        }
        std::vector<int> order(k_experts);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(),
                         [&](int a, int b) { return logits[a] > logits[b]; });
        double top_sum = 0.0;
        double top_e[k_topk];
        for (int r = 0; r < k_topk; ++r) {
            top_e[r] = std::exp(logits[order[r]] - logits[order[0]]);
            top_sum += top_e[r];
        }
        for (int r = 0; r < k_topk; ++r) {
            const std::size_t off = static_cast<std::size_t>(i) * k_topk + r;
            if (gi[off] != order[r]) ok = false;
            rw[off] = top_e[r] / top_sum;
        }
    }
    char what[96];
    std::snprintf(what, sizeof(what), "router_softmax_256_fused M=%d%s%s", m, ties ? " ties" : "",
                  with_extra ? " +extra" : "");
    std::printf("%s %s: ids %s\n", ok ? "PASS" : "FAIL", what, ok ? "match" : "differ");
    ok &= OracleCheck{what, 1e-4, 1e-5, 1.0}(gw, rw);
    if (with_extra) {
        const auto gex = bf16_download(dex);
        std::vector<double> rex(static_cast<std::size_t>(m)), rnd(static_cast<std::size_t>(m));
        for (int i = 0; i < m; ++i) {
            double s = 0.0;
            for (int k = 0; k < k_hidden; ++k) {
                s += static_cast<double>(ew[static_cast<std::size_t>(k)]) *
                     x[static_cast<std::size_t>(i) * k_hidden + k];
            }
            rex[static_cast<std::size_t>(i)] = s;
            rnd[static_cast<std::size_t>(i)] = rbf(s);
        }
        ok &= OracleCheck{"router extra row", 1.0 / 64.0, 2e-5, 0.02}(gex, rex, &rnd);
    }
    return ok;
}

bool test_gemv_bf16_prepared(const GpuContext& ctx, Rng& rng, int m, int k) {
    const std::vector<float> x = randn_bf16(rng, static_cast<std::size_t>(m) * k, 1.0);
    DeviceArray<uint16_t> dx(to_bf16(x));
    dense::prepare_q8_1(dx.get(), m, k, true, ctx.stream.get());

    bool ok = true;
    auto check_mat = [&](const DenseMat& w, const char* tag) {
        DeviceArray<uint16_t> out(static_cast<std::size_t>(m) * w.rows);
        dense::gemv_bf16_prepared(dx.get(), m, k, w.desc(), out.get(), ctx.facts, ctx.paths,
                                  ctx.stream.get());
        ctx.sync();
        const auto got = bf16_download(out);
        std::vector<double> ref(got.size()), rnd(got.size());
        for (int i = 0; i < m; ++i) {
            for (int r = 0; r < w.rows; ++r) {
                const double v = w.dot(r, &x[static_cast<std::size_t>(i) * k]);
                ref[static_cast<std::size_t>(i) * w.rows + r] = v;
                rnd[static_cast<std::size_t>(i) * w.rows + r] = rbf(v);
            }
        }
        if (w.fmt == weights::DenseFormat::bf16) {
            ok &= OracleCheck{tag, 1.0 / 64.0, 2e-5, 0.02}(got, ref, &rnd);
        } else {
            ok &= check_dp4a_parity(tag, got, ref);
        }
    };

    check_mat(make_q8_split_dense(rng, 512, k, 0.04), "gemv_bf16_prepared q8_0_split");
    check_mat(make_dense(rng, 256, k, weights::DenseFormat::q4_k, 0.04), "gemv_bf16_prepared q4_k");
    check_mat(make_dense(rng, 512, k, weights::DenseFormat::q5_k, 0.04), "gemv_bf16_prepared q5_k");
    check_mat(make_dense(rng, 640, k, weights::DenseFormat::q6_k, 0.04), "gemv_bf16_prepared q6_k");
    check_mat(make_dense(rng, 256, k, weights::DenseFormat::iq4_xs, 0.04),
              "gemv_bf16_prepared iq4_xs");
    check_mat(make_dense(rng, 64, k, weights::DenseFormat::bf16, 0.04),
              "gemv_bf16_prepared bf16_fallback");
    return ok;
}

bool test_gemv_gated_mix(const GpuContext& ctx, Rng& rng, int m, int groups, int group_dim,
                         int k, weights::DenseFormat fmt, bool with_tap, bool emit_q8,
                         bool x_q8_ready, bool split_q8 = false) {
    const int rows = groups * group_dim;
    const DenseMat w =
        split_q8 ? make_q8_split_dense(rng, rows, k, 0.04) : make_dense(rng, rows, k, fmt, 0.04);
    const DenseMat w_next = make_dense(rng, 256, group_dim, weights::DenseFormat::q8_0, 0.04);
    const std::vector<float> x = randn_bf16(rng, static_cast<std::size_t>(m) * k, 1.0);
    const std::vector<float> xn = randn_bf16(rng, static_cast<std::size_t>(m) * rows, 0.5);
    DeviceArray<uint16_t> dx(to_bf16(x));
    DeviceArray<uint16_t> dxn(to_bf16(xn));
    DeviceArray<uint16_t> out(static_cast<std::size_t>(m) * group_dim);
    const int num_taps = 4;
    const int tap_slot = 2;
    DeviceArray<uint16_t> dtaps(static_cast<std::size_t>(m) * num_taps * group_dim);
    DeviceArray<uint16_t> next_got(static_cast<std::size_t>(m) * w_next.rows);

    SEPPIA_TEST_CHECK(dense::can_gemv_gated_mix(w.desc(), m, groups, group_dim));
    if (x_q8_ready) {
        dense::prepare_q8_1(dx.get(), m, k, dense::q8_1_needs_sum(fmt), ctx.stream.get(), 1);
    }
    dense::GatedMixSpec spec{};
    spec.groups = groups;
    spec.group_dim = group_dim;
    spec.q8_in_slot = 1;
    spec.q8_out_slot = 0;
    spec.emit_q8 = emit_q8;
    if (with_tap) {
        spec.tap_out = dtaps.get();
        spec.tap_row_elems = static_cast<std::size_t>(num_taps) * group_dim;
        spec.tap_col_offset = static_cast<std::size_t>(tap_slot) * group_dim;
    }
    dense::gemv_gated_mix(dx.get(), dxn.get(), m, k, w.desc(), spec, x_q8_ready, out.get(),
                          ctx.facts, ctx.paths, ctx.stream.get());
    if (emit_q8) {
        dense::gemv_bf16_prepared(out.get(), m, group_dim, w_next.desc(), next_got.get(), ctx.facts,
                                  ctx.paths, ctx.stream.get(), 0);
    }
    ctx.sync();

    DeviceArray<uint16_t> gate_bf16(static_cast<std::size_t>(m) * rows);
    dense::gemv_bf16(dx.get(), m, k, w.desc(), gate_bf16.get(), ctx.facts, ctx.paths,
                     ctx.stream.get());
    ctx.sync();
    const auto gate = bf16_download(gate_bf16);
    const auto got = bf16_download(out);

    std::vector<float> ref_f(static_cast<std::size_t>(m) * group_dim);
    std::vector<double> ref_d(ref_f.size());
    for (int i = 0; i < m; ++i) {
        for (int d = 0; d < group_dim; ++d) {
            double acc = 0.0;
            for (int g = 0; g < groups; ++g) {
                const std::size_t off = (static_cast<std::size_t>(i) * groups + g) * group_dim + d;
                const double sg = 1.0 / (1.0 + std::exp(-static_cast<double>(gate[off])));
                acc += static_cast<double>(xn[off]) * sg;
            }
            const double val = rbf(acc / static_cast<double>(groups));
            ref_f[static_cast<std::size_t>(i) * group_dim + d] = static_cast<float>(val);
            ref_d[static_cast<std::size_t>(i) * group_dim + d] = val;
        }
    }

    bool ok = check_dp4a_parity("gemv_gated_mix", got, ref_d);
    if (with_tap) {
        const auto taps = bf16_download(dtaps);
        std::vector<float> got_tap(got.size());
        for (int i = 0; i < m; ++i) {
            for (int d = 0; d < group_dim; ++d) {
                got_tap[static_cast<std::size_t>(i) * group_dim + d] =
                    taps[(static_cast<std::size_t>(i) * num_taps + tap_slot) * group_dim + d];
            }
        }
        ok &= check_dp4a_parity("gemv_gated_mix tap", got_tap, ref_d);
    }
    if (emit_q8) {
        DeviceArray<uint16_t> dref_out(to_bf16(ref_f));
        DeviceArray<uint16_t> next_ref(static_cast<std::size_t>(m) * w_next.rows);
        dense::gemv_bf16(dref_out.get(), m, group_dim, w_next.desc(), next_ref.get(), ctx.facts,
                         ctx.paths, ctx.stream.get());
        ctx.sync();
        const auto nr_h = bf16_download(next_ref);
        std::vector<double> nr_d(nr_h.begin(), nr_h.end());
        ok &= check_dp4a_parity("gemv_gated_mix emit_q8", bf16_download(next_got), nr_d);
    }
    return ok;
}

bool test_gemv_silu_q8(const GpuContext& ctx, Rng& rng, int m, int silu_rows, int tail_rows,
                       int k, weights::DenseFormat fmt, bool split_q8, bool x_q8_ready) {
    const int rows = silu_rows + tail_rows;
    const DenseMat w =
        split_q8 ? make_q8_split_dense(rng, rows, k, 0.04) : make_dense(rng, rows, k, fmt, 0.04);
    const DenseMat w_up = make_dense(rng, 256, silu_rows, weights::DenseFormat::q6_k, 0.04);
    const std::vector<float> x = randn_bf16(rng, static_cast<std::size_t>(m) * k, 1.0);
    DeviceArray<uint16_t> dx(to_bf16(x));
    DeviceArray<uint16_t> lo_bf16(static_cast<std::size_t>(m) * silu_rows);
    DeviceArray<float> tail(static_cast<std::size_t>(m) * std::max(1, tail_rows));
    DeviceArray<uint16_t> up_got(static_cast<std::size_t>(m) * w_up.rows);

    const bool is_native = fmt == weights::DenseFormat::bf16 ||
                           fmt == weights::DenseFormat::fp8 || fmt == weights::DenseFormat::int8;
    SEPPIA_TEST_CHECK(dense::can_gemv_silu_q8(w.desc(), m, silu_rows, tail_rows));
    if (x_q8_ready && !is_native) {
        dense::prepare_q8_1(dx.get(), m, k, dense::q8_1_needs_sum(fmt), ctx.stream.get(), 0);
    }
    dense::SiluQ8Spec spec{};
    spec.silu_rows = silu_rows;
    spec.tail_rows = tail_rows;
    spec.pre_scale = 0.25f;
    spec.tail_scale = 2.0f;
    spec.q8_in_slot = 0;
    spec.q8_out_slot = 1;
    dense::gemv_silu_q8(dx.get(), m, k, w.desc(), spec, x_q8_ready, lo_bf16.get(),
                        tail_rows > 0 ? tail.get() : nullptr, ctx.facts, ctx.paths,
                        ctx.stream.get());
    if (!is_native) {
        dense::gemv_bf16_prepared(lo_bf16.get(), m, silu_rows, w_up.desc(), up_got.get(), ctx.facts,
                                  ctx.paths, ctx.stream.get(), 1);
    }
    ctx.sync();

    DeviceArray<uint16_t> raw_bf16(static_cast<std::size_t>(m) * rows);
    dense::gemv_bf16(dx.get(), m, k, w.desc(), raw_bf16.get(), ctx.facts, ctx.paths,
                     ctx.stream.get());
    ctx.sync();
    const auto raw = bf16_download(raw_bf16);
    const auto got_lo = bf16_download(lo_bf16);
    const auto got_tail = tail.download();
    const auto got_up = bf16_download(up_got);

    std::vector<float> ref_lo(static_cast<std::size_t>(m) * silu_rows);
    std::vector<double> ref_lo_d(ref_lo.size());
    std::vector<double> ref_tail_d(static_cast<std::size_t>(m) * tail_rows);
    for (int i = 0; i < m; ++i) {
        for (int r = 0; r < silu_rows; ++r) {
            const float v = raw[static_cast<std::size_t>(i) * rows + r] * spec.pre_scale;
            const double sv = static_cast<double>(v) / (1.0 + std::exp(-static_cast<double>(v)));
            ref_lo[static_cast<std::size_t>(i) * silu_rows + r] = static_cast<float>(rbf(sv));
            ref_lo_d[static_cast<std::size_t>(i) * silu_rows + r] = rbf(sv);
        }
        for (int t = 0; t < tail_rows; ++t) {
            const float v =
                raw[static_cast<std::size_t>(i) * rows + silu_rows + t] * spec.pre_scale;
            ref_tail_d[static_cast<std::size_t>(i) * tail_rows + t] =
                spec.tail_scale / (1.0 + std::exp(-static_cast<double>(v)));
        }
    }

    bool ok = check_dp4a_parity("gemv_silu_q8 lo", got_lo, ref_lo_d);
    if (tail_rows > 0) {
        std::vector<float> got_t(got_tail.begin(),
                                 got_tail.begin() + static_cast<std::size_t>(m) * tail_rows);
        ok &= check_dp4a_parity("gemv_silu_q8 tail", got_t, ref_tail_d);
    }
    if (!is_native) {
        DeviceArray<uint16_t> dref_lo(to_bf16(ref_lo));
        DeviceArray<uint16_t> up_ref(static_cast<std::size_t>(m) * w_up.rows);
        dense::gemv_bf16(dref_lo.get(), m, silu_rows, w_up.desc(), up_ref.get(), ctx.facts,
                         ctx.paths, ctx.stream.get());
        ctx.sync();
        const auto up_ref_h = bf16_download(up_ref);
        std::vector<double> up_ref_d(up_ref_h.begin(), up_ref_h.end());
        ok &= check_dp4a_parity("gemv_silu_q8 chained q8_slot=1", got_up, up_ref_d);
    }
    return ok;
}

bool test_gemv_swiglu_bf16_prepared(const GpuContext& ctx, Rng& rng, int m, int rows, int k,
                                    weights::DenseFormat fmt, bool split_q8 = false) {
    const DenseMat wg =
        split_q8 ? make_q8_split_dense(rng, rows, k, 0.04) : make_dense(rng, rows, k, fmt, 0.04);
    const DenseMat wu =
        split_q8 ? make_q8_split_dense(rng, rows, k, 0.04) : make_dense(rng, rows, k, fmt, 0.04);
    const std::vector<float> x = randn_bf16(rng, static_cast<std::size_t>(m) * k, 1.0);
    DeviceArray<uint16_t> dx(to_bf16(x));
    DeviceArray<uint16_t> out(static_cast<std::size_t>(m) * rows);

    const bool is_native = fmt == weights::DenseFormat::bf16 ||
                           fmt == weights::DenseFormat::fp8 || fmt == weights::DenseFormat::int8;
    SEPPIA_TEST_CHECK(dense::supports_gemv_swiglu(wg.desc(), wu.desc(), m));
    if (!is_native) {
        dense::prepare_q8_1(dx.get(), m, k, dense::q8_1_needs_sum(fmt), ctx.stream.get());
    }
    dense::gemv_swiglu_bf16_prepared(dx.get(), m, k, wg.desc(), wu.desc(), out.get(), ctx.facts,
                                     ctx.paths, ctx.stream.get());
    ctx.sync();
    const auto got = bf16_download(out);
    DeviceArray<float> g_f32(static_cast<std::size_t>(m) * rows);
    DeviceArray<float> u_f32(static_cast<std::size_t>(m) * rows);
    dense::gemv(dx.get(), m, k, wg.desc(), g_f32.get(), ctx.facts, ctx.paths, ctx.stream.get());
    dense::gemv(dx.get(), m, k, wu.desc(), u_f32.get(), ctx.facts, ctx.paths, ctx.stream.get());
    ctx.sync();
    const auto gv = g_f32.download();
    const auto uv = u_f32.download();
    std::vector<double> sep_ref(got.size());
    double err2 = 0.0, ref2 = 0.0;
    for (int i = 0; i < m; ++i) {
        for (int r = 0; r < rows; ++r) {
            const std::size_t idx = static_cast<std::size_t>(i) * rows + r;
            const double sg = gv[idx];
            const double su = uv[idx];
            sep_ref[idx] = (sg / (1.0 + std::exp(-sg))) * su;
            const double g = wg.dot(r, &x[static_cast<std::size_t>(i) * k]);
            const double u = wu.dot(r, &x[static_cast<std::size_t>(i) * k]);
            const double rv = (g / (1.0 + std::exp(-g))) * u;
            const double d = static_cast<double>(got[idx]) - rv;
            err2 += d * d;
            ref2 += rv * rv;
        }
    }
    const double rel_l2 = ref2 > 0.0 ? std::sqrt(err2 / ref2) : std::sqrt(err2);
    char what[96];
    std::snprintf(what, sizeof(what), "gemv_swiglu_bf16_prepared M=%d [%d,%d] %.*s%s", m, rows, k,
                  static_cast<int>(weights::name_of(fmt).size()), weights::name_of(fmt).data(),
                  split_q8 ? "_split" : "");
    double sep_err2 = 0.0, sep_ref2 = 0.0;
    for (std::size_t idx = 0; idx < got.size(); ++idx) {
        const double d = static_cast<double>(got[idx]) - sep_ref[idx];
        sep_err2 += d * d;
        sep_ref2 += sep_ref[idx] * sep_ref[idx];
    }
    const double sep_rel_l2 = sep_ref2 > 0.0 ? std::sqrt(sep_err2 / sep_ref2) : std::sqrt(sep_err2);
    bool ok = (sep_rel_l2 < 1.0e-2) && (rel_l2 < 2.0e-2);
    std::printf("%s %s: sep_rel_l2=%.5f f64_rel_l2=%.5f\n", ok ? "PASS" : "FAIL", what,
                sep_rel_l2, rel_l2);
    if (dense::can_gemv_swiglu_q8(wg.desc(), wu.desc(), m)) {
        const DenseMat wd = make_dense(rng, 256, rows, weights::DenseFormat::q8_0, 0.04);
        DeviceArray<uint16_t> q8_out_bf16(static_cast<std::size_t>(m) * rows);
        DeviceArray<uint16_t> down_got(static_cast<std::size_t>(m) * wd.rows);
        const bool ok_q8 = dense::gemv_swiglu_bf16_prepared(
            dx.get(), m, k, wg.desc(), wu.desc(), q8_out_bf16.get(), ctx.facts, ctx.paths,
            ctx.stream.get(), 0, 1);
        SEPPIA_TEST_CHECK(ok_q8);
        dense::gemv_bf16_prepared(q8_out_bf16.get(), m, rows, wd.desc(), down_got.get(), ctx.facts,
                                  ctx.paths, ctx.stream.get(), 1);
        DeviceArray<uint16_t> down_ref(static_cast<std::size_t>(m) * wd.rows);
        dense::gemv_bf16(out.get(), m, rows, wd.desc(), down_ref.get(), ctx.facts, ctx.paths,
                         ctx.stream.get());
        ctx.sync();
        const auto dr_h = bf16_download(down_ref);
        std::vector<double> dr_d(dr_h.begin(), dr_h.end());
        std::vector<double> got_d(got.begin(), got.end());
        ok &= check_dp4a_parity("gemv_swiglu_q8 out_bf16", bf16_download(q8_out_bf16), got_d);
        ok &= check_dp4a_parity("gemv_swiglu_q8 chained down", bf16_download(down_got), dr_d);
    }
    return ok;
}

struct BenchPool {
    std::size_t data_bytes = 0;
    std::size_t scale_bytes = 0;
    std::size_t slot_bytes = 0;
    int slots = 0;
    DeviceArray<uint8_t> buf;

    BenchPool(std::size_t data, std::size_t scales, std::size_t min_pool_bytes = (192ull << 20))
        : data_bytes(data), scale_bytes(scales),
          slot_bytes(((data + scales) + 4095) & ~std::size_t(4095)),
          slots(static_cast<int>(std::max<std::size_t>(2, min_pool_bytes / slot_bytes + 1))),
          buf(slot_bytes * static_cast<std::size_t>(slots)) {
        CUDA_CHECK(cudaMemset(buf.get(), 0x11, buf.bytes()));
        cuda::sync_setup(nullptr);
    }

    weights::Dense desc(int slot, int rows, int cols, weights::DenseFormat fmt) {
        weights::Dense d{};
        uint8_t* base = buf.get() + static_cast<std::size_t>(slot % slots) * slot_bytes;
        d.data = base;
        d.scales = scale_bytes > 0 ? base + ((data_bytes + 255) & ~std::size_t(255)) : nullptr;
        d.rows = rows;
        d.cols = cols;
        d.format = fmt;
        return d;
    }
};

std::size_t dense_bytes(weights::DenseFormat fmt, int rows, int cols) {
    const std::size_t n = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    switch (fmt) {
        case weights::DenseFormat::q5_k: return n / 256 * 176;
        case weights::DenseFormat::q6_k: return n / 256 * 210;
        default: return n;
    }
}

void run_gemv_bench(const GpuContext& ctx) {
    using F = weights::DenseFormat;
    const Stream s = ctx.stream.get();
    std::printf("GPU facts: sms=%d sm=%d.%d\n", ctx.facts.sms, ctx.facts.cc_major,
                ctx.facts.cc_minor);
    DeviceArray<uint16_t> x(static_cast<std::size_t>(8) * 16384);
    DeviceArray<uint16_t> xn(static_cast<std::size_t>(8) * 8192);
    CUDA_CHECK(cudaMemset(x.get(), 0x3c, x.bytes()));
    CUDA_CHECK(cudaMemset(xn.get(), 0x3c, xn.bytes()));
    DeviceArray<uint16_t> out(static_cast<std::size_t>(8) * 262144);
    DeviceArray<float> tail(64);

    auto report = [&](const char* tag, int m, std::size_t bytes, double us) {
        std::printf("%-28s M=%d | %8.2f us | %7.1f GB/s\n", tag, m, us,
                    static_cast<double>(bytes) / (us * 1e3));
    };
    const std::size_t cold_pool_bytes =
        std::max<std::size_t>(64ull << 20, 2 * static_cast<std::size_t>(ctx.facts.l2_bytes));
    auto gemv_case = [&](const char* tag, F fmt, int rows, int cols, int m) {
        const bool split = fmt == F::q8_0;
        const std::size_t db = dense_bytes(fmt, rows, cols);
        const std::size_t sb = split ? static_cast<std::size_t>(rows) * (cols / 32) * 2 : 0;
        BenchPool pool(db, sb, cold_pool_bytes);
        dense::prepare_q8_1(x.get(), m, cols, dense::q8_1_needs_sum(fmt), s, 0);
        const double us = graph_avg_us(s, pool.slots * 4, [&](int it) {
            dense::gemv_bf16_prepared(x.get(), m, cols, pool.desc(it, rows, cols, fmt), out.get(),
                                      ctx.facts, ctx.paths, s, 0);
        });
        report(tag, m, db + sb, us);
    };

    for (int m : {8, 1}) {
        gemv_case("q8_0 [2048,4096]", F::q8_0, 2048, 4096, m);
        gemv_case("q8_0 [2048,512]", F::q8_0, 2048, 512, m);
        gemv_case("q8_0 [9216,2048]", F::q8_0, 9216, 2048, m);
        gemv_case("q5_k [12288,2048]", F::q5_k, 12288, 2048, m);
        gemv_case("q6_k [248320,2048]", F::q6_k, 248320, 2048, m);
        {
            const int rows = 260;
            const int cols = 8192;
            const std::size_t db = dense_bytes(F::q8_0, rows, cols);
            const std::size_t sb = static_cast<std::size_t>(rows) * (cols / 32) * 2;
            BenchPool pool(db, sb);
            dense::SiluQ8Spec spec{};
            spec.silu_rows = 256;
            spec.tail_rows = 4;
            spec.pre_scale = 0.25f;
            spec.tail_scale = 2.0f;
            spec.q8_in_slot = 0;
            spec.q8_out_slot = 1;
            dense::prepare_q8_1(x.get(), m, cols, false, s, 0);
            const double us = graph_avg_us(s, pool.slots * 4, [&](int it) {
                dense::gemv_silu_q8(x.get(), m, cols, pool.desc(it, rows, cols, F::q8_0), spec,
                                    true, out.get(), tail.get(), ctx.facts, ctx.paths, s);
            });
            report("silu_q8 [260,8192]", m, db + sb, us);
        }
        {
            const int rows = 8192;
            const int cols = 256;
            const std::size_t db = dense_bytes(F::q6_k, rows, cols);
            BenchPool pool(db, 0);
            dense::GatedMixSpec spec{};
            spec.groups = 4;
            spec.group_dim = 2048;
            spec.q8_in_slot = 1;
            spec.q8_out_slot = 0;
            spec.emit_q8 = true;
            dense::prepare_q8_1(x.get(), m, cols, false, s, 1);
            const double us = graph_avg_us(s, pool.slots * 4, [&](int it) {
                dense::gemv_gated_mix(x.get(), xn.get(), m, cols,
                                      pool.desc(it, rows, cols, F::q6_k), spec, true, out.get(),
                                      ctx.facts, ctx.paths, s);
            });
            report("gated_mix q6_k [8192,256]", m, db, us);
        }
        {
            const int rows = 8192;
            const int cols = 256;
            const std::size_t db = static_cast<std::size_t>(rows) * cols;
            const std::size_t sb = static_cast<std::size_t>(rows) * (cols / 32) * 2;
            BenchPool pool(db, sb);
            dense::GatedMixSpec spec{};
            spec.groups = 4;
            spec.group_dim = 2048;
            spec.q8_in_slot = 1;
            spec.q8_out_slot = 0;
            spec.emit_q8 = true;
            dense::prepare_q8_1(x.get(), m, cols, false, s, 1);
            const double us = graph_avg_us(s, pool.slots * 4, [&](int it) {
                dense::gemv_gated_mix(x.get(), xn.get(), m, cols,
                                      pool.desc(it, rows, cols, F::q8_0), spec, true, out.get(),
                                      ctx.facts, ctx.paths, s);
            });
            report("gated_mix q8_0 [8192,256]", m, db + sb, us);
        }
        {
            const int rows = 512;
            const int cols = 2048;
            const std::size_t db = dense_bytes(F::q8_0, rows, cols);
            const std::size_t sb = static_cast<std::size_t>(rows) * (cols / 32) * 2;
            BenchPool pg(db, sb);
            BenchPool pu(db, sb);
            dense::prepare_q8_1(x.get(), m, cols, false, s, 0);
            const double us = graph_avg_us(s, pg.slots * 4, [&](int it) {
                (void)dense::gemv_swiglu_bf16_prepared(
                    x.get(), m, cols, pg.desc(it, rows, cols, F::q8_0),
                    pu.desc(it, rows, cols, F::q8_0), out.get(), ctx.facts, ctx.paths, s, 0, 1);
            });
            report("swiglu q8_0 2x[512,2048]", m, 2 * (db + sb), us);
        }
    }
}

bool test_s8tc_16x32(const GpuContext& ctx, Rng& rng) {
    bool ok = true;
    auto repack = [&](const DenseMat& raw, DeviceArray<uint8_t>& buf) {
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
    };

    for (auto fmt : {weights::DenseFormat::q4_0, weights::DenseFormat::q5_0,
                     weights::DenseFormat::q8_0, weights::DenseFormat::q4_k,
                     weights::DenseFormat::q5_k, weights::DenseFormat::q6_k,
                     weights::DenseFormat::iq4_nl, weights::DenseFormat::iq4_xs}) {
        const int rows = (fmt == weights::DenseFormat::q8_0) ? 260 : 512;
        const int cols = 512;
        const DenseMat raw = make_dense(rng, rows, cols, fmt, 0.04);
        DeviceArray<uint8_t> tiles;
        const weights::Dense w_s8 = repack(raw, tiles);

        DeviceArray<uint16_t> dq_raw(static_cast<std::size_t>(rows) * cols);
        DeviceArray<uint16_t> dq_s8(static_cast<std::size_t>(rows) * cols);
        dense::dequant_rows(raw.desc(), dq_raw.get(), ctx.stream.get());
        dense::dequant_rows(w_s8, dq_s8.get(), ctx.stream.get());
        ctx.sync();
        const auto h_raw = bf16_download(dq_raw);
        const auto h_s8 = bf16_download(dq_s8);
        std::vector<double> d_raw(h_raw.begin(), h_raw.end());
        char tag[96];
        std::snprintf(tag, sizeof(tag), "s8tc dequant_rows %.*s",
                      static_cast<int>(weights::name_of(fmt).size()), weights::name_of(fmt).data());
        ok &= check_dp4a_parity(tag, h_s8, d_raw);

        for (int m : {1, 8, 32}) {
            const std::vector<float> x = randn_bf16(rng, static_cast<std::size_t>(m) * cols, 0.5);
            DeviceArray<uint16_t> dx(to_bf16(x));
            DeviceArray<uint16_t> y_s8(static_cast<std::size_t>(m) * rows);
            if (m <= 8) {
                dense::prepare_q8_1(dx.get(), m, cols, dense::q8_1_needs_sum(fmt),
                                    ctx.stream.get(), 0);
                dense::gemv_bf16_prepared(dx.get(), m, cols, w_s8, y_s8.get(), ctx.facts,
                                          ctx.paths, ctx.stream.get(), 0);
            } else {
                const std::size_t ws_b = dense::small_gemm_q8_scratch_bytes(m, cols);
                DeviceArray<uint8_t> ws(ws_b);
                dense::small_gemm_bf16(dx.get(), m, cols, w_s8, y_s8.get(), ws.get(), ws_b, false,
                                       ctx.facts, ctx.paths, ctx.stream.get());
            }
            ctx.sync();
            std::vector<double> ref(static_cast<std::size_t>(m) * rows);
            for (int mi = 0; mi < m; ++mi) {
                for (int r = 0; r < rows; ++r) {
                    ref[static_cast<std::size_t>(mi) * rows + r] =
                        raw.dot(r, &x[static_cast<std::size_t>(mi) * cols]);
                }
            }
            std::snprintf(tag, sizeof(tag), "s8tc gemv/small M=%d %.*s", m,
                          static_cast<int>(weights::name_of(fmt).size()),
                          weights::name_of(fmt).data());
            ok &= check_dp4a_parity(tag, bf16_download(y_s8), ref);
        }
    }

    {
        const int rows = 260, silu_rows = 256, tail_rows = 4, cols = 8192;
        const DenseMat raw_dn = make_dense(rng, rows, cols, weights::DenseFormat::q8_0, 0.02);
        const DenseMat raw_up = make_dense(rng, 8192, 256, weights::DenseFormat::q6_k, 0.04);
        DeviceArray<uint8_t> t_dn, t_up;
        const weights::Dense w_dn = repack(raw_dn, t_dn);
        const weights::Dense w_up = repack(raw_up, t_up);

        for (int m : {1, 2, 4, 8}) {
            const std::vector<float> xn = randn_bf16(rng, static_cast<std::size_t>(m) * cols, 0.5);
            DeviceArray<uint16_t> dxn(to_bf16(xn));
            DeviceArray<uint16_t> silu_raw(static_cast<std::size_t>(m) * silu_rows);
            DeviceArray<uint16_t> silu_s8(static_cast<std::size_t>(m) * silu_rows);
            DeviceArray<float> tail_raw(static_cast<std::size_t>(m) * tail_rows);
            DeviceArray<float> tail_s8(static_cast<std::size_t>(m) * tail_rows);
            DeviceArray<uint16_t> mix_raw(static_cast<std::size_t>(m) * 2048);
            DeviceArray<uint16_t> mix_s8(static_cast<std::size_t>(m) * 2048);
            DeviceArray<uint16_t> tap_s8(static_cast<std::size_t>(m) * 2048);

            dense::SiluQ8Spec sspec{silu_rows, tail_rows, 0.25f, 2.0f, 0, 1};
            dense::GatedMixSpec mspec{4, 2048, 1, 0, true, tap_s8.get(), 2048, 0};

            dense::gemv_silu_q8(dxn.get(), m, cols, raw_dn.desc(), sspec, false, silu_raw.get(),
                                tail_raw.get(), ctx.facts, ctx.paths, ctx.stream.get());
            dense::gemv_gated_mix(silu_raw.get(), dxn.get(), m, 256, raw_up.desc(), mspec, true,
                                  mix_raw.get(), ctx.facts, ctx.paths, ctx.stream.get());
            ctx.sync();

            const auto sr = bf16_download(silu_raw);
            std::vector<double> sr_d(sr.begin(), sr.end());
            const auto tr = tail_raw.download();
            std::vector<double> tr_d(tr.begin(), tr.end());
            const auto mr = bf16_download(mix_raw);
            std::vector<double> mr_d(mr.begin(), mr.end());

            for (int test_sms : {82, 128, 188}) {
                gpu::Facts f_sms = ctx.facts;
                f_sms.sms = test_sms;
                for (int rep = 0; rep < 2; ++rep) {
                    silu_s8.poison_nan(ctx.stream.get());
                    tail_s8.poison_nan(ctx.stream.get());
                    mix_s8.poison_nan(ctx.stream.get());
                    tap_s8.poison_nan(ctx.stream.get());
                    dense::gemv_silu_q8(dxn.get(), m, cols, w_dn, sspec, false, silu_s8.get(),
                                        tail_s8.get(), f_sms, ctx.paths, ctx.stream.get());
                    dense::gemv_gated_mix(silu_s8.get(), dxn.get(), m, 256, w_up, mspec, true,
                                          mix_s8.get(), f_sms, ctx.paths, ctx.stream.get());
                    ctx.sync();
                    ok &= check_dp4a_parity("s8tc silu_q8 sms", bf16_download(silu_s8), sr_d);
                    ok &= check_dp4a_parity("s8tc silu_q8 tail sms", tail_s8.download(), tr_d);
                    ok &= check_dp4a_parity("s8tc gated_mix split_s", bf16_download(mix_s8), mr_d);
                    SEPPIA_TEST_CHECK(mix_s8.download() == tap_s8.download());
                }
            }
            gpu::Facts f188 = ctx.facts;
            f188.sms = 188;
            verify_graph_capture_parity(
                ctx.stream.get(),
                [&] {
                    dense::gemv_silu_q8(dxn.get(), m, cols, w_dn, sspec, false, silu_s8.get(),
                                        tail_s8.get(), f188, ctx.paths, ctx.stream.get());
                    dense::gemv_gated_mix(silu_s8.get(), dxn.get(), m, 256, w_up, mspec, true,
                                          mix_s8.get(), f188, ctx.paths, ctx.stream.get());
                },
                mix_s8,
                [&] {
                    silu_s8.poison_nan(ctx.stream.get());
                    tail_s8.poison_nan(ctx.stream.get());
                    tap_s8.poison_nan(ctx.stream.get());
                });
        }

        {
            const DenseMat raw_g = make_dense(rng, 512, 2048, weights::DenseFormat::q8_0, 0.03);
            const DenseMat raw_u = make_dense(rng, 512, 2048, weights::DenseFormat::q8_0, 0.03);
            const DenseMat raw_o = make_dense(rng, 2048, 512, weights::DenseFormat::q8_0, 0.03);
            DeviceArray<uint8_t> tg, tu, to;
            const weights::Dense wg = repack(raw_g, tg);
            const weights::Dense wu = repack(raw_u, tu);
            const weights::Dense wo = repack(raw_o, to);
            for (int m : {1, 2, 4, 8}) {
                const std::vector<float> x = randn_bf16(rng, static_cast<std::size_t>(m) * 2048, 0.5);
                DeviceArray<uint16_t> dx(to_bf16(x));
                DeviceArray<uint16_t> sw_out(static_cast<std::size_t>(m) * 512);
                DeviceArray<uint16_t> dn_out(static_cast<std::size_t>(m) * 2048);
                std::vector<double> sw_ref(static_cast<std::size_t>(m) * 512);
                for (int mi = 0; mi < m; ++mi) {
                    for (int r = 0; r < 512; ++r) {
                        const double g = raw_g.dot(r, &x[static_cast<std::size_t>(mi) * 2048]);
                        const double u = raw_u.dot(r, &x[static_cast<std::size_t>(mi) * 2048]);
                        sw_ref[static_cast<std::size_t>(mi) * 512 + r] =
                            (g / (1.0 + std::exp(-g))) * u;
                    }
                }
                for (int test_sms : {82, 128, 188}) {
                    gpu::Facts f_sms = ctx.facts;
                    f_sms.sms = test_sms;
                    for (int rep = 0; rep < 2; ++rep) {
                        sw_out.poison_nan(ctx.stream.get());
                        dn_out.poison_nan(ctx.stream.get());
                        dense::prepare_q8_1(dx.get(), m, 2048, false, ctx.stream.get(), 0);
                        SEPPIA_TEST_CHECK(dense::gemv_swiglu_bf16_prepared(
                            dx.get(), m, 2048, wg, wu, sw_out.get(), f_sms, ctx.paths,
                            ctx.stream.get(), 0, 1));
                        dense::gemv_bf16_prepared(sw_out.get(), m, 512, wo, dn_out.get(), f_sms,
                                                  ctx.paths, ctx.stream.get(), 1);
                        ctx.sync();
                        const double rl2 = rel_l2(bf16_download(sw_out), sw_ref);
                        const bool sw_ok = std::isfinite(rl2) && rl2 < 2.0e-2;
                        std::printf("%s s8tc swiglu M=%d sms=%d rep=%d: rel_l2=%.5f\n",
                                    sw_ok ? "PASS" : "FAIL", m, test_sms, rep, rl2);
                        ok &= sw_ok;
                        for (uint16_t bits : dn_out.download()) {
                            SEPPIA_TEST_CHECK(std::isfinite(bf16_to_f32(bits)));
                        }
                    }
                }
                gpu::Facts f188 = ctx.facts;
                f188.sms = 188;
                verify_graph_capture_parity(
                    ctx.stream.get(),
                    [&] {
                        dense::prepare_q8_1(dx.get(), m, 2048, false, ctx.stream.get(), 0);
                        SEPPIA_TEST_CHECK(dense::gemv_swiglu_bf16_prepared(
                            dx.get(), m, 2048, wg, wu, sw_out.get(), f188, ctx.paths,
                            ctx.stream.get(), 0, 1));
                        dense::gemv_bf16_prepared(sw_out.get(), m, 512, wo, dn_out.get(), f188,
                                                  ctx.paths, ctx.stream.get(), 1);
                    },
                    dn_out,
                    [&] { sw_out.poison_nan(ctx.stream.get()); });
            }
        }

        {
            const int m = 32;
            const std::vector<float> xn = randn_bf16(rng, static_cast<std::size_t>(m) * cols, 0.5);
            DeviceArray<uint16_t> dxn(to_bf16(xn));
            DeviceArray<float> tail_s8(static_cast<std::size_t>(m) * tail_rows);
            DeviceArray<uint16_t> mix_s8(static_cast<std::size_t>(m) * 2048);
            const std::size_t ws_b =
                dense::small_gemm_hc_mix_scratch_bytes(m, cols, rows, silu_rows);
            DeviceArray<uint8_t> ws(ws_b);
            dense::small_gemm_hc_mix(dxn.get(), m, cols, w_dn, w_up, silu_rows, tail_rows, 4, 2048,
                                     0.25f, 2.0f, tail_s8.get(), mix_s8.get(), nullptr, 0, 0,
                                     ws.get(), ws_b, ctx.facts, ctx.paths, ctx.stream.get());
            ctx.sync();
            const auto got_t = tail_s8.download();
            const auto got_m = bf16_download(mix_s8);
            std::vector<double> ref_t(static_cast<std::size_t>(m) * tail_rows);
            std::vector<double> ref_m(static_cast<std::size_t>(m) * 2048);
            for (int mi = 0; mi < m; ++mi) {
                std::vector<float> silu(silu_rows);
                for (int r = 0; r < silu_rows; ++r) {
                    const double v = raw_dn.dot(r, &xn[static_cast<std::size_t>(mi) * cols]) * 0.25;
                    silu[r] = static_cast<float>(v / (1.0 + std::exp(-v)));
                }
                for (int r = 0; r < tail_rows; ++r) {
                    const double v =
                        raw_dn.dot(silu_rows + r, &xn[static_cast<std::size_t>(mi) * cols]) * 0.25;
                    ref_t[static_cast<std::size_t>(mi) * tail_rows + r] =
                        2.0 / (1.0 + std::exp(-v));
                }
                for (int d = 0; d < 2048; ++d) {
                    double acc = 0.0;
                    for (int g = 0; g < 4; ++g) {
                        const double u = raw_up.dot(g * 2048 + d, silu.data());
                        const double sig = 1.0 / (1.0 + std::exp(-u));
                        acc += sig * xn[static_cast<std::size_t>(mi) * cols + g * 2048 + d];
                    }
                    ref_m[static_cast<std::size_t>(mi) * 2048 + d] = acc * 0.25;
                }
            }
            ok &= check_dp4a_parity("s8tc small_gemm_hc_mix tail", got_t, ref_t);
            double sum_sq = 0.0, ref_sq = 0.0;
            for (std::size_t i = 0; i < got_m.size(); ++i) {
                const double d = static_cast<double>(got_m[i]) - ref_m[i];
                sum_sq += d * d;
                ref_sq += ref_m[i] * ref_m[i];
            }
            const double rel = std::sqrt(sum_sq / (ref_sq + 1e-30));
            SEPPIA_TEST_CHECK(rel < 2.0e-2);
            std::printf("PASS s8tc small_gemm_hc_mix out: n=%zu rel_l2=%.5f\n", got_m.size(), rel);
        }
    }

    {
        const DenseMat raw_ba = make_dense(rng, 64, 2048, weights::DenseFormat::q8_0, 0.04);
        const DenseMat raw_oo = make_dense(rng, 2048, 4096, weights::DenseFormat::q8_0, 0.02);
        DeviceArray<uint8_t> t_ba, t_oo;
        const weights::Dense w_ba = repack(raw_ba, t_ba);
        const weights::Dense w_oo = repack(raw_oo, t_oo);
        for (const auto& [name, raw, w] : std::vector<std::tuple<const char*, const DenseMat*, weights::Dense>>{
                 {"s8tc splitk gdn.ba [64,2048]", &raw_ba, w_ba},
                 {"s8tc splitk ssm_out [2048,4096]", &raw_oo, w_oo}}) {
            const int m = 8;
            const std::vector<float> x =
                randn_bf16(rng, static_cast<std::size_t>(m) * static_cast<std::size_t>(w.cols), 0.5);
            DeviceArray<uint16_t> dx(to_bf16(x));
            DeviceArray<uint16_t> y_s8(static_cast<std::size_t>(m) * static_cast<std::size_t>(w.rows));
            dense::prepare_q8_1(dx.get(), m, w.cols, false, ctx.stream.get(), 0);
            dense::gemv_bf16_prepared(dx.get(), m, w.cols, w, y_s8.get(), ctx.facts, ctx.paths,
                                      ctx.stream.get(), 0);
            ctx.sync();
            std::vector<double> ref(static_cast<std::size_t>(m) * static_cast<std::size_t>(w.rows));
            for (int mi = 0; mi < m; ++mi) {
                for (int r = 0; r < w.rows; ++r) {
                    ref[static_cast<std::size_t>(mi) * static_cast<std::size_t>(w.rows) +
                        static_cast<std::size_t>(r)] =
                        raw->dot(r, &x[static_cast<std::size_t>(mi) * static_cast<std::size_t>(w.cols)]);
                }
            }
            ok &= check_dp4a_parity(name, bf16_download(y_s8), ref);
        }
    }

    {
        const int rows = 512, cols = 2048;
        const DenseMat raw_g = make_dense(rng, rows, cols, weights::DenseFormat::q8_0, 0.04);
        const DenseMat raw_u = make_dense(rng, rows, cols, weights::DenseFormat::q8_0, 0.04);
        DeviceArray<uint8_t> tg, tu;
        const weights::Dense wg = repack(raw_g, tg);
        const weights::Dense wu = repack(raw_u, tu);
        for (int m : {1, 8}) {
            const std::vector<float> x = randn_bf16(rng, static_cast<std::size_t>(m) * cols, 0.5);
            DeviceArray<uint16_t> dx(to_bf16(x));
            DeviceArray<uint16_t> y_s8(static_cast<std::size_t>(m) * rows);
            dense::prepare_q8_1(dx.get(), m, cols, false, ctx.stream.get(), 0);
            const bool emitted = dense::gemv_swiglu_bf16_prepared(
                dx.get(), m, cols, wg, wu, y_s8.get(), ctx.facts, ctx.paths, ctx.stream.get(), 0,
                1);
            SEPPIA_TEST_CHECK(emitted);
            ctx.sync();
            const auto got = bf16_download(y_s8);
            double sum_sq = 0.0, ref_sq = 0.0;
            for (int mi = 0; mi < m; ++mi) {
                for (int r = 0; r < rows; ++r) {
                    const double gv = raw_g.dot(r, &x[static_cast<std::size_t>(mi) * cols]);
                    const double uv = raw_u.dot(r, &x[static_cast<std::size_t>(mi) * cols]);
                    const double ref = (gv / (1.0 + std::exp(-gv))) * uv;
                    const double d = static_cast<double>(got[static_cast<std::size_t>(mi) * rows + r]) - ref;
                    sum_sq += d * d;
                    ref_sq += ref * ref;
                }
            }
            const double rel = std::sqrt(sum_sq / (ref_sq + 1e-30));
            SEPPIA_TEST_CHECK(rel < 2.0e-2);
            std::printf("PASS s8tc swiglu_q8 M=%d: n=%zu rel_l2=%.5f\n", m, got.size(), rel);
        }
    }

    return ok;
}

bool test_pack_bf16_to_q8_0(GpuContext& ctx, Rng& rng) {
    bool ok = true;
    dense::pack_bf16_to_q8_0(nullptr, 0, 32, nullptr, ctx.stream.get());

    for (const auto [rows, cols] :
         std::initializer_list<std::pair<int, int>>{{1, 32}, {64, 256}, {512, 2048}}) {
        const std::size_t n = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
        const std::size_t n_blk = n / 32u;
        std::vector<float> vals = randn_bf16(rng, n, 0.5);

        for (int j = 0; j < 32; ++j) vals[static_cast<std::size_t>(j)] = (j & 1) ? -0.0f : 0.0f;
        if (n_blk >= 2) {
            for (int j = 0; j < 32; ++j) vals[32u + static_cast<std::size_t>(j)] = 1e-10f;
        }
        if (n_blk >= 3) {
            for (int j = 0; j < 32; ++j) vals[64u + static_cast<std::size_t>(j)] = 0.0f;
            vals[64u + 13u] = -5.0f;
        }
        if (n_blk >= 4) {
            for (int j = 0; j < 32; ++j) {
                vals[96u + static_cast<std::size_t>(j)] = (j % 2 == 0 ? 1.0f : -1.0f) * 80.0f;
            }
        }
        if (n_blk >= 5) {
            for (int j = 0; j < 32; ++j) {
                vals[128u + static_cast<std::size_t>(j)] = (j & 1) ? -1e12f : 1e12f;
            }
        }
        if (n_blk >= 6) {
            for (int j = 0; j < 32; ++j) {
                vals[160u + static_cast<std::size_t>(j)] =
                    (j % 3 == 0) ? std::numeric_limits<float>::quiet_NaN()
                                 : ((j % 3 == 1) ? std::numeric_limits<float>::infinity()
                                                 : -std::numeric_limits<float>::infinity());
            }
        }
        const std::vector<uint16_t> in_bf16 = to_bf16(vals);
        for (std::size_t i = 0; i < n; ++i) vals[i] = bf16_to_f32(in_bf16[i]);

        DeviceArray<uint16_t> d_in(in_bf16);
        DeviceArray<uint8_t> d_q8(n_blk * sizeof(kq::BlockQ8_0));
        d_q8.poison(0xFF, ctx.stream.get());
        dense::pack_bf16_to_q8_0(d_in.get(), rows, cols, d_q8.get(), ctx.stream.get());

        DeviceArray<uint16_t> d_out(n);
        d_out.poison_nan(ctx.stream.get());
        const weights::Dense w_q8{d_q8.get(), nullptr, nullptr, nullptr, rows, cols, 0,
                                  weights::DenseFormat::q8_0};
        dense::dequant_rows(w_q8, d_out.get(), ctx.stream.get());
        ctx.sync();

        const std::vector<uint8_t> raw_q8 = d_q8.download();
        const std::vector<uint16_t> out_bf16 = d_out.download();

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
            const kq::BlockQ8_0 clamp_blk = read_blk(4);
            edge_ok &= (clamp_blk.d == f32_to_f16(65504.0f));
            for (int j = 0; j < 32; ++j) edge_ok &= (clamp_blk.qs[j] == ((j & 1) ? -127 : 127));
        }
        if (n_blk >= 6) edge_ok &= is_zero_blk(read_blk(5));

        double err2 = 0.0;
        double ref2 = 0.0;
        bool finite_ok = true;
        int cpu_mismatch = 0;
        float blk_f32[32];
        for (std::size_t b = 0; b < n_blk; ++b) {
            const kq::BlockQ8_0 blk = read_blk(b);
            kq::dequant_block(blk, blk_f32);
            const bool measure_l2 = (b != 4u && b != 5u);
            for (int j = 0; j < 32; ++j) {
                const std::size_t idx = b * 32u + static_cast<std::size_t>(j);
                const float got = bf16_to_f32(out_bf16[idx]);
                if (!std::isfinite(got)) finite_ok = false;
                if (out_bf16[idx] != f32_to_bf16(blk_f32[j])) ++cpu_mismatch;
                if (measure_l2) {
                    const double d = static_cast<double>(got) - static_cast<double>(vals[idx]);
                    err2 += d * d;
                    ref2 += static_cast<double>(vals[idx]) * static_cast<double>(vals[idx]);
                }
            }
        }
        const double rel_l2 = ref2 > 0.0 ? std::sqrt(err2 / ref2) : std::sqrt(err2);
        const bool case_ok = edge_ok && finite_ok && (cpu_mismatch == 0) && (rel_l2 < 0.005);
        std::printf("%s pack_bf16_to_q8_0 [%d,%d]: rel_l2=%.6f edge_ok=%d cpu_mismatch=%d\n",
                    case_ok ? "PASS" : "FAIL", rows, cols, rel_l2, edge_ok ? 1 : 0, cpu_mismatch);
        ok &= case_ok;
    }
    return ok;
}

}  // namespace

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("kernels_dense_gemv", [] {
        GpuContext ctx;
        if (const char* env = std::getenv("SEPPIA_GEMV_BENCH");
            env != nullptr && env[0] != '\0' && std::strcmp(env, "0") != 0) {
            run_gemv_bench(ctx);
            return;
        }
        Rng rng(20261201);
        bool ok = true;

        for (auto fmt : {weights::DenseFormat::bf16, weights::DenseFormat::fp8,
                         weights::DenseFormat::int8, weights::DenseFormat::int4,
                         weights::DenseFormat::q4_k, weights::DenseFormat::q6_k,
                         weights::DenseFormat::q8_0}) {
            ok &= test_proj(ctx, rng, 1, fmt, false, true);
            ok &= test_proj(ctx, rng, 3, fmt, true, false);
            ok &= test_gemv(ctx, rng, 2, 256, k_h, fmt);
            ok &= test_dequant_and_quantize(ctx, rng, fmt);
        }
        ok &= test_proj(ctx, rng, 8, weights::DenseFormat::bf16, false, false);
        ok &= test_proj(ctx, rng, 4, weights::DenseFormat::int4, false, true, false);
        ok &= test_proj_row_map(ctx, rng, 1, weights::DenseFormat::int8);
        ok &= test_proj_row_map(ctx, rng, 3, weights::DenseFormat::q4_k);

        for (auto fmt : {weights::DenseFormat::int4, weights::DenseFormat::q4_k,
                         weights::DenseFormat::q6_k, weights::DenseFormat::q8_0}) {
            ok &= test_gemv(ctx, rng, 4, 128, 512, fmt);
        }

        const MixCase mix_cases[] = {
            {.nb = 0, .q = 1, .base = true, .write = false, .bf16 = true},
            {.nb = 1, .q = 1, .base = true, .write = true, .abl = edit::AblationKind::plain, .partial = true},
            {.nb = 2, .q = 3, .base = true, .write = true, .abl = edit::AblationKind::gated, .abl_offset = 0.2f, .f32 = true, .partial = true},
            {.nb = 3, .q = 1, .base = false, .write = true, .abl = edit::AblationKind::detected, .det_thresh = 0.1f, .steer_alpha = 0.5f, .partial = true, .side = true},
            {.nb = 5, .q = 4, .base = true, .write = true, .steer_alpha = -0.3f, .f32 = true},
        };
        for (int m : {1, 3}) {
            for (const MixCase& mc : mix_cases) ok &= test_mix(ctx, rng, m, mc);
        }

        ok &= test_gates(ctx, rng, 1, 1, false);
        ok &= test_gates(ctx, rng, 3, 4, true);
        ok &= test_gates(ctx, rng, 3, 8, false);

        for (int m : {1, 2, 3, 8}) ok &= test_router_non_coop(ctx, rng, m, m == 2);

        {
            Rng fp8_rng(0x587cf8ULL);
            ok &= test_dequant_fp8_rows(ctx, fp8_rng, weights::DenseFormat::q8_0, 70, 128);
        }
        for (auto fmt : {weights::DenseFormat::q8_0, weights::DenseFormat::q4_k,
                         weights::DenseFormat::q5_k, weights::DenseFormat::q6_k,
                         weights::DenseFormat::iq4_xs}) {
            ok &= test_dequant_fp8_rows(ctx, rng, fmt, 70, 512);
            ok &= test_dequant_fp8_rows(ctx, rng, fmt, 70, 2048);
        }
        for (auto fmt : {weights::DenseFormat::q8_0, weights::DenseFormat::q4_k,
                         weights::DenseFormat::q5_k, weights::DenseFormat::q6_k,
                         weights::DenseFormat::iq4_xs}) {
            for (int m : {1, 8}) {
                ok &= test_gemv(ctx, rng, m, 640, 2048, fmt);
                ok &= test_gemv(ctx, rng, m, 512, 2048, fmt);
                ok &= test_gemv(ctx, rng, m, 260, 8192, fmt);
                ok &= test_gemv(ctx, rng, m, 64, 2048, fmt);
                ok &= test_gemv(ctx, rng, m, 256, 1280, fmt);
                ok &= test_gemv(ctx, rng, m, 512, 256, fmt);
                ok &= test_gemv_bf16(ctx, rng, m, 260, 8192, fmt);
                ok &= test_gemv_bf16(ctx, rng, m, 512, 2048, fmt);
                ok &= test_gemv_bf16(ctx, rng, m, 640, 2048, fmt);
            }
            ok &= test_gemv(ctx, rng, 1, 1, 2048, fmt);
        }
        for (auto fmt : {weights::DenseFormat::bf16, weights::DenseFormat::fp8,
                         weights::DenseFormat::int8}) {
            for (int m : {1, 8}) {
                ok &= test_gemv_bf16(ctx, rng, m, 256, 2048, fmt);
                ok &= test_gemv_bf16(ctx, rng, m, 128, 4096, fmt);
            }
        }
        for (int m : {1, 2, 4, 8}) ok &= test_router_softmax(ctx, rng, m, 2048, 256, 8, false);
        ok &= test_router_softmax(ctx, rng, 2, 2048, 256, 8, true);
        ok &= test_router_softmax(ctx, rng, 2, 256, 37, 4, false);
        ok &= test_router_softmax(ctx, rng, 2, 256, 256, 12, false);
        ok &= test_router_softmax(ctx, rng, 2, 256, 300, 8, false);
        ok &= test_router_softmax_nonfinite(ctx);

        for (int m : {1, 2, 4, 8}) {
            ok &= test_router_softmax_fused(ctx, rng, m, false, false);
            ok &= test_router_softmax_fused(ctx, rng, m, false, true);
        }
        ok &= test_router_softmax_fused(ctx, rng, 2, true, true);

        for (int m : {1, 8}) {
            ok &= test_q8_split_plane(ctx, rng, m, 256, 256);
            ok &= test_q8_split_plane(ctx, rng, m, 512, 2048);
            ok &= test_q8_split_plane(ctx, rng, m, 260, 8192);
            ok &= test_q8_split_plane(ctx, rng, m, 2048, 512);
            ok &= test_q8_split_plane(ctx, rng, m, 2048, 4096);
            ok &= test_q8_split_plane(ctx, rng, m, 1, 2048);
            ok &= test_gemv_bf16_prepared(ctx, rng, m, 2048);
        }
        for (auto fmt : {weights::DenseFormat::q8_0, weights::DenseFormat::q4_k,
                         weights::DenseFormat::q5_k, weights::DenseFormat::q6_k,
                         weights::DenseFormat::iq4_xs}) {
            for (int m : {1, 8}) {
                ok &= test_gemv_swiglu_bf16_prepared(ctx, rng, m, 512, 2048, fmt, false);
            }
        }
        for (int m : {1, 8}) {
            ok &= test_gemv_swiglu_bf16_prepared(ctx, rng, m, 512, 2048,
                                                 weights::DenseFormat::q8_0, true);
            ok &= test_gemv_swiglu_bf16_prepared(ctx, rng, m, 640, 2048,
                                                 weights::DenseFormat::q8_0, true);
        }

        for (int m : {1, 2, 3, 4, 8}) {
            ok &= test_gemv_silu_q8(ctx, rng, m, 256, 4, 8192, weights::DenseFormat::q8_0, true,
                                    true);
            ok &= test_gemv_silu_q8(ctx, rng, m, 256, 0, 8192, weights::DenseFormat::q8_0, true,
                                    false);
            ok &= test_gemv_silu_q8(ctx, rng, m, 256, 20, 4096, weights::DenseFormat::q8_0, true,
                                    true);
            ok &= test_gemv_silu_q8(ctx, rng, m, 256, 4, 256, weights::DenseFormat::q8_0, false,
                                    true);
            ok &= test_gemv_gated_mix(ctx, rng, m, 4, 2048, 256, weights::DenseFormat::q6_k, true,
                                      true, true);
            ok &= test_gemv_gated_mix(ctx, rng, m, 4, 2048, 256, weights::DenseFormat::q8_0, true,
                                      true, true, true);
            ok &= test_gemv_gated_mix(ctx, rng, m, 4, 2048, 256, weights::DenseFormat::q8_0, false,
                                      false, false, false);
        }
        for (int m : {1, 8}) {
            ok &= test_gemv_bf16_prepared(ctx, rng, m, 256);
            for (auto fmt : {weights::DenseFormat::int8, weights::DenseFormat::bf16}) {
                const DenseMat w = make_dense(rng, 256, 10240, fmt, 0.02);
                const std::vector<float> x = randn_bf16(rng, static_cast<std::size_t>(m) * 10240, 0.5);
                DeviceArray<uint16_t> dx(to_bf16(x));
                DeviceArray<uint16_t> out(static_cast<std::size_t>(m) * 256);
                SEPPIA_TEST_CHECK(dense::supports_gemv(w.desc(), m));
                dense::gemv_bf16(dx.get(), m, 10240, w.desc(), out.get(), ctx.facts, ctx.paths,
                                 ctx.stream.get());
                ctx.sync();
                const auto got = bf16_download(out);
                std::vector<double> ref(got.size()), rnd(got.size());
                for (int i = 0; i < m; ++i) {
                    for (int r = 0; r < 256; ++r) {
                        const double v = w.dot(r, &x[static_cast<std::size_t>(i) * 10240]);
                        ref[static_cast<std::size_t>(i) * 256 + r] = v;
                        rnd[static_cast<std::size_t>(i) * 256 + r] = rbf(v);
                    }
                }
                char tag[96];
                std::snprintf(tag, sizeof(tag), "gemv_bf16 M=%d [256,10240] %.*s", m,
                              static_cast<int>(weights::name_of(fmt).size()),
                              weights::name_of(fmt).data());
                const double tol = (fmt == weights::DenseFormat::int8) ? (1.0 / 32.0) : (1.0 / 64.0);
                ok &= OracleCheck{tag, tol, 2e-5, 0.02}(got, ref, &rnd);
            }
        }

        ok &= test_s8tc_16x32(ctx, rng);
        ok &= test_pack_bf16_to_q8_0(ctx, rng);

        Rng extra_rng(20261202);
        for (int sms : {82, 128, 188}) {
            const int max_barrier_ctas = (sms >= 160) ? 132 : (sms >= 112 ? 68 : 36);
            if (ctx.facts.sms * 2 >= max_barrier_ctas) {
                for (int m : {1, 2}) {
                    for (auto fmt : {weights::DenseFormat::bf16, weights::DenseFormat::int8,
                                     weights::DenseFormat::fp8}) {
                        ok &= test_gates(ctx, extra_rng, 1, m, false, sms, fmt);
                        ok &= test_mix_gate_router_fused(ctx, extra_rng, m, 3, sms, fmt);
                    }
                    ok &= test_mix_router_fused(ctx, extra_rng, m, 3, sms);
                }
            }
            for (auto fmt : {weights::DenseFormat::bf16, weights::DenseFormat::fp8,
                             weights::DenseFormat::int8}) {
                for (int m : {1, 2, 4, 8}) ok &= test_proj_conv(ctx, extra_rng, m, fmt, sms);
            }
        }
        for (auto fmt : {weights::DenseFormat::int8, weights::DenseFormat::fp8}) {
            ok &= test_gates(ctx, extra_rng, 3, 2, true, 0, fmt);
            ok &= test_gates(ctx, extra_rng, 3, 2, false, 0, fmt, true);
        }
        for (int m : {4, 8}) {
            ok &= test_mix_router_fused(ctx, extra_rng, m, 2);
            for (auto fmt : {weights::DenseFormat::bf16, weights::DenseFormat::int8,
                             weights::DenseFormat::fp8}) {
                ok &= test_mix_gate_router_fused(ctx, extra_rng, m, 3, 0, fmt);
            }
        }
        for (int m : {1, 2, 4}) {
            for (auto fmt : {weights::DenseFormat::bf16, weights::DenseFormat::int8,
                             weights::DenseFormat::fp8}) {
                ok &= test_mix_pair_gates_fused(ctx, extra_rng, m, 2, 1, fmt);
                ok &= test_mix_pair_gates_fused(ctx, extra_rng, m, 3, 3, fmt);
            }
        }

        Rng r2a_rng(20261214);
        for (auto fmt : {weights::DenseFormat::bf16, weights::DenseFormat::fp8,
                         weights::DenseFormat::int8}) {
            for (int m : {1, 4, 8}) {
                ok &= test_gemv_bf16(ctx, r2a_rng, m, 2048, 4096, fmt);
                ok &= test_gemv_bf16(ctx, r2a_rng, m, 512, 2048, fmt);
                ok &= test_gemv_bf16(ctx, r2a_rng, m, 2048, 512, fmt);
                ok &= test_gemv_bf16(ctx, r2a_rng, m, 64, 2048, fmt);
                ok &= test_gemv_bf16(ctx, r2a_rng, m, 260, 8192, fmt);
            }
            for (int m : {1, 2}) {
                ok &= test_gemv_swiglu_bf16_prepared(ctx, r2a_rng, m, 512, 2048, fmt, false);
                ok &= test_gemv_silu_q8(ctx, r2a_rng, m, 256, 4, 8192, fmt, false, false);
                ok &= test_gemv_silu_q8(ctx, r2a_rng, m, 256, 0, 8192, fmt, false, false);
                ok &= test_gemv_gated_mix(ctx, r2a_rng, m, 4, 2048, 256, fmt, true, false, false);
                ok &= test_gemv_gated_mix(ctx, r2a_rng, m, 4, 2048, 256, fmt, false, false, false);
            }
        }

        SEPPIA_TEST_CHECK(ok);
    });
}
