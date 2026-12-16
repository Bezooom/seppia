#pragma once

#include "test_gpu_utils.h"

#include "kernels/common/quant_blocks.cuh"
#include "models/common/nvfp4_reorder.h"
#include "seppia/weights.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <vector>

namespace seppia::test::l0 {

inline weights::Storage gguf_storage_of(weights::DenseFormat fmt) {
    using F = weights::DenseFormat;
    using S = weights::Storage;
    switch (fmt) {
        case F::q4_0: return S::q4_0;
        case F::q5_0: return S::q5_0;
        case F::q8_0: return S::q8_0;
        case F::q2_k: return S::q2_k;
        case F::q3_k: return S::q3_k;
        case F::q4_k: return S::q4_k;
        case F::q5_k: return S::q5_k;
        case F::q6_k: return S::q6_k;
        case F::iq4_nl:  return S::iq4_nl;
        case F::iq4_xs:  return S::iq4_xs;
        case F::mxfp4:   return S::mxfp4;
        case F::q4_1:    return S::q4_1;
        case F::q5_1:    return S::q5_1;
        case F::q2_0:    return S::q2_0;
        case F::iq1_s:   return S::iq1_s;
        case F::iq1_m:   return S::iq1_m;
        case F::iq2_xxs: return S::iq2_xxs;
        case F::iq2_xs:  return S::iq2_xs;
        case F::iq2_s:   return S::iq2_s;
        case F::iq3_xxs: return S::iq3_xxs;
        case F::iq3_s:   return S::iq3_s;
        default: throw std::invalid_argument("unexpected gguf dense format");
    }
}

inline weights::Storage gguf_storage_of(weights::ExpertFormat fmt) {
    using F = weights::ExpertFormat;
    using S = weights::Storage;
    switch (fmt) {
        case F::q4_0:    return S::q4_0;
        case F::q5_0:    return S::q5_0;
        case F::q2_k:    return S::q2_k;
        case F::q3_k:    return S::q3_k;
        case F::q4_k:    return S::q4_k;
        case F::q5_k:    return S::q5_k;
        case F::q6_k:    return S::q6_k;
        case F::q8_0:    return S::q8_0;
        case F::iq4_nl:  return S::iq4_nl;
        case F::iq4_xs:  return S::iq4_xs;
        case F::mxfp4:   return S::mxfp4;
        case F::q4_1:    return S::q4_1;
        case F::q5_1:    return S::q5_1;
        case F::q2_0:    return S::q2_0;
        case F::iq1_s:   return S::iq1_s;
        case F::iq1_m:   return S::iq1_m;
        case F::iq2_xxs: return S::iq2_xxs;
        case F::iq2_xs:  return S::iq2_xs;
        case F::iq2_s:   return S::iq2_s;
        case F::iq3_xxs: return S::iq3_xxs;
        case F::iq3_s:   return S::iq3_s;
        default: throw std::invalid_argument("unexpected gguf expert format");
    }
}

enum class GgufProfile { dense, moe, pruned };

inline void fill_gguf_row(Rng& rng, weights::Storage st, uint8_t* rp, int cols, double sd,
                          GgufProfile prof = GgufProfile::dense) {
    namespace kq = seppia::kernels;
    using S = weights::Storage;
    const bool is_moe = (prof == GgufProfile::moe);
    const bool is_pruned = (prof == GgufProfile::pruned);
    auto rand_bytes = [&](auto& arr) {
        for (uint8_t& v : arr) v = static_cast<uint8_t>(rng.next() & 0xFFu);
    };
    auto rand_d = [&](double div, double lo = 0.5, double hi = 1.5) {
        return f32_to_f16(static_cast<float>(sd / div * rng.uniform(lo, hi)));
    };
    auto det_d = [](float base, float step, int b, int mod) {
        return f32_to_f16(base + step * static_cast<float>(b % mod));
    };
    auto put = [&](int b, const auto& blk) {
        std::memcpy(rp + sz(b) * sizeof(blk), &blk, sizeof(blk));
    };
    if (st == S::q4_0) {
        for (int b = 0; b < cols / 32; ++b) {
            kq::BlockQ4_0 blk{};
            blk.d = is_pruned ? det_d(0.004f, 0.001f, b, 5) : rand_d(6.0);
            rand_bytes(blk.qs);
            put(b, blk);
        }
    } else if (st == S::q5_0) {
        for (int b = 0; b < cols / 32; ++b) {
            kq::BlockQ5_0 blk{};
            blk.d = is_pruned ? det_d(0.003f, 0.001f, b, 5) : rand_d(12.0);
            rand_bytes(blk.qh);
            rand_bytes(blk.qs);
            put(b, blk);
        }
    } else if (st == S::iq4_nl) {
        for (int b = 0; b < cols / 32; ++b) {
            kq::BlockIQ4_NL blk{};
            blk.d = is_pruned ? det_d(0.0005f, 0.0002f, b, 5) : rand_d(64.0);
            rand_bytes(blk.qs);
            put(b, blk);
        }
    } else if (st == S::q8_0) {
        for (int b = 0; b < cols / 32; ++b) {
            kq::BlockQ8_0 blk{};
            blk.d = is_pruned ? det_d(0.002f, 0.001f, b, 5) : rand_d(64.0);
            for (int8_t& q : blk.qs) {
                q = is_pruned
                        ? static_cast<int8_t>(std::clamp(static_cast<int>(std::lround(rng.normal() * 8.0)), -127, 127))
                        : static_cast<int8_t>(static_cast<int>(rng.next() % 255) - 127);
            }
            put(b, blk);
        }
    } else if (st == S::mxfp4) {
        for (int b = 0; b < cols / 32; ++b) {
            kq::BlockMXFP4 blk{};
            blk.e = static_cast<uint8_t>(120 + (b % 5));
            rand_bytes(blk.qs);
            put(b, blk);
        }
    } else if (st == S::q4_1) {
        for (int b = 0; b < cols / 32; ++b) {
            kq::BlockQ4_1 blk{};
            blk.d = rand_d(8.0);
            blk.m = rand_d(12.0, -0.5, 0.5);
            rand_bytes(blk.qs);
            put(b, blk);
        }
    } else if (st == S::q5_1) {
        for (int b = 0; b < cols / 32; ++b) {
            kq::BlockQ5_1 blk{};
            blk.d = rand_d(16.0);
            blk.m = rand_d(16.0, -0.5, 0.5);
            rand_bytes(blk.qh);
            rand_bytes(blk.qs);
            put(b, blk);
        }
    } else if (st == S::q2_0) {
        for (int b = 0; b < cols / 64; ++b) {
            kq::BlockQ2_0 blk{};
            blk.d = rand_d(4.0);
            rand_bytes(blk.qs);
            put(b, blk);
        }
    } else if (st == S::iq1_s) {
        for (int b = 0; b < cols / 256; ++b) {
            kq::BlockIQ1_S blk{};
            blk.d = rand_d(12.0);
            rand_bytes(blk.qs);
            for (uint16_t& h : blk.qh) h = static_cast<uint16_t>(rng.next() & 0xFFFFu);
            put(b, blk);
        }
    } else if (st == S::iq1_m) {
        for (int b = 0; b < cols / 256; ++b) {
            kq::BlockIQ1_M blk{};
            rand_bytes(blk.qs);
            rand_bytes(blk.qh);
            const uint16_t d_bits = rand_d(12.0);
            for (int k = 0; k < 4; ++k) {
                const uint16_t lo12 = static_cast<uint16_t>(rng.next() & 0x0FFFu);
                const uint16_t nib = static_cast<uint16_t>((d_bits >> (4 * k)) & 0x0Fu);
                const uint16_t word = static_cast<uint16_t>(lo12 | (nib << 12));
                blk.scales[2 * k + 0] = static_cast<uint8_t>(word & 0xFFu);
                blk.scales[2 * k + 1] = static_cast<uint8_t>(word >> 8);
            }
            put(b, blk);
        }
    } else if (st == S::iq2_xxs) {
        for (int b = 0; b < cols / 256; ++b) {
            kq::BlockIQ2_XXS blk{};
            blk.d = rand_d(64.0);
            for (uint16_t& q : blk.qs) q = static_cast<uint16_t>(rng.next() & 0xFFFFu);
            put(b, blk);
        }
    } else if (st == S::iq2_xs) {
        for (int b = 0; b < cols / 256; ++b) {
            kq::BlockIQ2_XS blk{};
            blk.d = rand_d(64.0);
            for (uint16_t& q : blk.qs) q = static_cast<uint16_t>(rng.next() & 0xFFFFu);
            rand_bytes(blk.scales);
            put(b, blk);
        }
    } else if (st == S::iq2_s) {
        for (int b = 0; b < cols / 256; ++b) {
            kq::BlockIQ2_S blk{};
            blk.d = rand_d(64.0);
            rand_bytes(blk.qs);
            rand_bytes(blk.qh);
            rand_bytes(blk.scales);
            put(b, blk);
        }
    } else if (st == S::iq3_xxs) {
        for (int b = 0; b < cols / 256; ++b) {
            kq::BlockIQ3_XXS blk{};
            blk.d = rand_d(64.0);
            rand_bytes(blk.qs);
            put(b, blk);
        }
    } else if (st == S::iq3_s) {
        for (int b = 0; b < cols / 256; ++b) {
            kq::BlockIQ3_S blk{};
            blk.d = rand_d(64.0);
            rand_bytes(blk.qs);
            rand_bytes(blk.qh);
            rand_bytes(blk.signs);
            rand_bytes(blk.scales);
            put(b, blk);
        }
    } else if (st == S::q2_k) {
        for (int b = 0; b < cols / 256; ++b) {
            kq::BlockQ2_K blk{};
            blk.d = is_pruned ? det_d(0.004f, 0.001f, b, 4) : rand_d(8.0);
            blk.dmin = is_pruned ? det_d(0.002f, 0.0005f, b, 3) : rand_d(12.0, 0.2, 1.0);
            rand_bytes(blk.scales);
            rand_bytes(blk.qs);
            put(b, blk);
        }
    } else if (st == S::q3_k) {
        for (int b = 0; b < cols / 256; ++b) {
            kq::BlockQ3_K blk{};
            blk.d = is_pruned ? det_d(0.002f, 0.0005f, b, 4) : rand_d(is_moe ? 32.0 : 16.0);
            rand_bytes(blk.hmask);
            rand_bytes(blk.qs);
            rand_bytes(blk.scales);
            put(b, blk);
        }
    } else if (st == S::q4_k) {
        for (int b = 0; b < cols / 256; ++b) {
            kq::BlockQ4_K blk{};
            blk.d = is_pruned ? det_d(0.002f, 0.0005f, b, 4) : rand_d(8.0);
            blk.dmin = is_pruned ? det_d(0.001f, 0.0004f, b, 3) : rand_d(12.0, 0.2, 1.0);
            rand_bytes(blk.scales);
            rand_bytes(blk.qs);
            put(b, blk);
        }
    } else if (st == S::q5_k) {
        for (int b = 0; b < cols / 256; ++b) {
            kq::BlockQ5_K blk{};
            blk.d = is_pruned ? det_d(0.0015f, 0.0004f, b, 4) : rand_d(is_moe ? 16.0 : 12.0);
            blk.dmin = is_pruned ? det_d(0.001f, 0.0003f, b, 3) : rand_d(is_moe ? 12.0 : 16.0, 0.2, 1.0);
            rand_bytes(blk.scales);
            rand_bytes(blk.qh);
            rand_bytes(blk.qs);
            put(b, blk);
        }
    } else if (st == S::iq4_xs) {
        for (int b = 0; b < cols / 256; ++b) {
            kq::BlockIQ4_XS blk{};
            blk.d = is_pruned ? det_d(0.0004f, 0.0001f, b, 5) : rand_d(is_moe ? 128.0 : 64.0);
            blk.scales_h = static_cast<uint16_t>(rng.next() & 0xFFFFu);
            rand_bytes(blk.scales_l);
            rand_bytes(blk.qs);
            put(b, blk);
        }
    } else {
        for (int b = 0; b < cols / 256; ++b) {
            kq::BlockQ6_K blk{};
            if (!is_moe) blk.d = is_pruned ? det_d(0.001f, 0.0003f, b, 5) : rand_d(16.0);
            rand_bytes(blk.ql);
            rand_bytes(blk.qh);
            for (int8_t& sc : blk.scales) {
                sc = is_moe ? static_cast<int8_t>(rng.next() & 0xFFu)
                            : (is_pruned ? static_cast<int8_t>(static_cast<int>(rng.next() % 17) - 8)
                                         : static_cast<int8_t>(static_cast<int>(rng.next() % 127) - 63));
            }
            if (is_moe) blk.d = rand_d(128.0);
            put(b, blk);
        }
    }
}

struct DenseMat {
    int rows = 0;
    int cols = 0;
    weights::DenseFormat fmt = weights::DenseFormat::bf16;
    int group_elems = 0;
    bool has_zeros = false;
    std::vector<double> ref_vals;
    std::vector<uint8_t> raw_host;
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
        const double* row = &ref_vals[sz(r, cols)];
        for (int k = 0; k < cols; ++k) s += row[k] * static_cast<double>(x[k]);
        return s;
    }

    std::vector<float> ref_f32() const {
        std::vector<float> out(ref_vals.size());
        for (std::size_t i = 0; i < ref_vals.size(); ++i) out[i] = static_cast<float>(ref_vals[i]);
        return out;
    }
};

template <class T>
inline std::vector<uint8_t> as_bytes_vec(const std::vector<T>& v) {
    std::vector<uint8_t> out(v.size() * sizeof(T));
    if (!out.empty()) std::memcpy(out.data(), v.data(), out.size());
    return out;
}

inline DenseMat make_dense(Rng& rng, int rows, int cols, weights::DenseFormat fmt, double sd,
                           bool with_zeros = true, int dup_row_src = -1, int dup_row_dst = -1,
                           GgufProfile prof = GgufProfile::dense) {
    SEPPIA_TEST_CHECK(rows >= 0 && cols >= 0);
    DenseMat m;
    m.rows = rows;
    m.cols = cols;
    m.fmt = fmt;
    m.ref_vals.resize(sz(rows, cols));

    if (fmt == weights::DenseFormat::bf16) {
        const auto v = randn_bf16(rng, sz(rows, cols), sd);
        for (std::size_t i = 0; i < v.size(); ++i) m.ref_vals[i] = v[i];
        m.data.emplace(as_bytes_vec(to_bf16(v)));
    } else if (fmt == weights::DenseFormat::fp8 || fmt == weights::DenseFormat::int8) {
        const bool is_fp8 = (fmt == weights::DenseFormat::fp8);
        std::vector<uint8_t> codes(sz(rows, cols));
        m.row_scales.resize(sz(rows));
        for (int r = 0; r < rows; ++r) {
            m.row_scales[sz(r)] = static_cast<float>(sd / 64.0 * rng.uniform(0.5, 1.5));
            if (is_fp8) {
                for (int k = 0; k < cols; ++k) {
                    const uint8_t c = f32_to_e4m3(static_cast<float>(rng.normal() * 64.0));
                    codes[sz(r, cols) + sz(k)] = c;
                    m.ref_vals[sz(r, cols) + sz(k)] =
                        static_cast<double>(fp8_e4m3_to_f32(c)) * static_cast<double>(m.row_scales[sz(r)]);
                }
            } else {
                for (int k = 0; k < cols; k += 4) {
                    int q[4];
                    for (int j = 0; j < 4; ++j) {
                        q[j] = static_cast<int>(rng.uniform() * 255.0) - 127;
                        m.ref_vals[sz(r, cols) + sz(k + j)] =
                            static_cast<double>(q[j]) * static_cast<double>(m.row_scales[sz(r)]);
                    }
                    pack_int8_sm(q, &codes[sz(r, cols) + sz(k)]);
                }
            }
        }
        m.data.emplace(codes);
        m.scales.emplace(as_bytes_vec(m.row_scales));
    } else if (fmt == weights::DenseFormat::int4) {
        m.group_elems = 128;
        m.has_zeros = with_zeros;
        const std::size_t ng = sz(cols) / 128u;
        const std::size_t nw = sz(cols) / 8u;
        const std::size_t zstride = (ng + 1u) / 2u;
        std::vector<uint32_t> words(sz(rows) * nw, 0u);
        std::vector<uint16_t> scales(sz(rows) * ng, 0u);
        std::vector<uint8_t> zeros(sz(rows) * zstride, 0u);
        for (int r = 0; r < rows; ++r) {
            if (r == dup_row_dst && dup_row_src >= 0 && dup_row_src < rows) {
                if (nw > 0) std::memcpy(&words[sz(r) * nw], &words[sz(dup_row_src) * nw], nw * sizeof(uint32_t));
                if (ng > 0) std::memcpy(&scales[sz(r) * ng], &scales[sz(dup_row_src) * ng], ng * sizeof(uint16_t));
                if (zstride > 0) std::memcpy(&zeros[sz(r) * zstride], &zeros[sz(dup_row_src) * zstride], zstride);
                if (cols > 0) std::memcpy(&m.ref_vals[sz(r, cols)], &m.ref_vals[sz(dup_row_src, cols)], sz(cols) * sizeof(double));
                continue;
            }
            for (std::size_t g = 0; g < ng; ++g) {
                const uint16_t sc_h =
                    (prof == GgufProfile::pruned)
                        ? f32_to_f16(0.005f + 0.002f * static_cast<float>(g % 5u))
                        : f32_to_f16(static_cast<float>(sd * rng.uniform(0.3, 1.5)));
                const float sc = f16_to_f32(sc_h);
                scales[sz(r) * ng + g] = sc_h;
                int z = 8;
                if (with_zeros) {
                    z = static_cast<int>(rng.next() % 16);
                    uint8_t& zb = zeros[sz(r) * zstride + (g >> 1)];
                    zb = (g & 1u) ? static_cast<uint8_t>((zb & 0x0Fu) | (z << 4))
                                  : static_cast<uint8_t>((zb & 0xF0u) | z);
                }
                for (std::size_t wi = 0; wi < 16u; ++wi) {
                    uint32_t w = 0u;
                    for (std::size_t ni = 0; ni < 8u; ++ni) {
                        const int q = static_cast<int>(rng.next() % 16);
                        w |= static_cast<uint32_t>(q) << (4u * ni);
                        m.ref_vals[sz(r, cols) + g * 128u + wi * 8u + ni] =
                            (static_cast<double>(q) - static_cast<double>(z)) * static_cast<double>(sc);
                    }
                    words[sz(r) * nw + g * 16u + wi] = w;
                }
            }
        }
        m.data.emplace(as_bytes_vec(words));
        m.scales.emplace(as_bytes_vec(scales));
        if (with_zeros) m.zeros.emplace(zeros);
    } else {
        const weights::Storage st = gguf_storage_of(fmt);
        const std::size_t row_bytes = weights::storage_bytes(st, sz(cols)).value();
        std::vector<uint8_t> raw(sz(rows) * row_bytes, 0u);
        std::vector<float> tmp(sz(cols));
        for (int r = 0; r < rows; ++r) {
            uint8_t* rp = raw.data() + sz(r) * row_bytes;
            if (r == dup_row_dst && dup_row_src >= 0 && dup_row_src < rows) {
                std::memcpy(rp, raw.data() + sz(dup_row_src) * row_bytes, row_bytes);
                if (cols > 0) std::memcpy(&m.ref_vals[sz(r, cols)], &m.ref_vals[sz(dup_row_src, cols)], sz(cols) * sizeof(double));
                continue;
            }
            fill_gguf_row(rng, st, rp, cols, sd, prof);
            model::dequant_row_f32(st, rp, cols, tmp.data());
            for (int k = 0; k < cols; ++k) m.ref_vals[sz(r, cols) + sz(k)] = tmp[sz(k)];
        }
        m.raw_host = std::move(raw);
        m.data.emplace(m.raw_host);
    }
    return m;
}

inline DenseMat make_q8_split_dense(Rng& rng, int rows, int cols, double sd) {
    DenseMat m;
    m.rows = rows;
    m.cols = cols;
    m.fmt = weights::DenseFormat::q8_0;
    m.ref_vals.resize(sz(rows, cols));
    const std::size_t n_blk = sz(rows, cols / 32);
    std::vector<uint8_t> qs(sz(rows, cols));
    std::vector<uint8_t> ds(n_blk * 2);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < cols / 32; ++b) {
            const std::size_t gb = sz(r, cols / 32) + sz(b);
            const uint16_t dh = f32_to_f16(static_cast<float>(sd / 64.0 * rng.uniform(0.5, 1.5)));
            const float df = f16_to_f32(dh);
            std::memcpy(ds.data() + gb * 2, &dh, 2);
            for (int j = 0; j < 32; ++j) {
                const int8_t q = static_cast<int8_t>(static_cast<int>(rng.next() % 255) - 127);
                qs[gb * 32 + sz(j)] = static_cast<uint8_t>(q);
                m.ref_vals[sz(r, cols) + sz(b * 32 + j)] = static_cast<double>(q) * static_cast<double>(df);
            }
        }
    }
    m.data.emplace(qs);
    m.scales.emplace(ds);
    return m;
}

}  // namespace seppia::test::l0
