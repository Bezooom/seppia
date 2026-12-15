#include "l0_common.h"

#include "kernels/common/quant_blocks.cuh"
#include "kernels/common/s8tc_moe_layout.h"
#include "kernels/moe/cache.h"
#include "kernels/moe/moe.h"
#include "nn/moe.h"
#include "models/common/nvfp4_reorder.h"
#include "weights/repack_moe.h"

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

#ifdef SEPPIA_HAS_SM120A
namespace seppia::test::l0 {
void launch_nvfp4_mma_probe_120a(int tid_a, int tid_b, const uint8_t* a_codes,
                                 const uint8_t* a_scales, const uint8_t* b_codes,
                                 const uint8_t* b_scales, float* out_c, cudaStream_t stream);
void launch_nvfp4_cvt_probe_120a(const float* in_f32, uint32_t* out_u32, cudaStream_t stream);
}  // namespace seppia::test::l0
#endif

using namespace seppia;
using namespace seppia::test::l0;
namespace moe = seppia::kernels::moe;
namespace kq = seppia::kernels;

namespace {

constexpr int k_h = seppia::models::inkling2::k_hidden;
constexpr int k_i = seppia::models::inkling2::k_inter;
constexpr int k_topk = seppia::models::inkling2::k_top_k;
constexpr int k_e_total = seppia::models::inkling2::k_experts;
constexpr int k_e_alloc = 10;

double swiglu_vals(double gr, double ur) noexcept {
    return softcap(gr, 4.0) / (1.0 + std::exp(-gr)) * softcap(ur, 25.0);
}

double swiglu_ref(double g, double u) noexcept {
    const double gr = rbf(g);
    const double ur = rbf(u);
    return softcap(gr, 4.0) / (1.0 + std::exp(-gr)) * softcap(ur, 25.0);
}

struct ExpertMatrix {
    int rows = 0;
    int cols = 0;
    weights::ExpertFormat fmt = weights::ExpertFormat::nvfp4;
    std::vector<float> decoded;
    std::vector<float> decoded_exact;
    std::optional<DeviceArray<uint8_t>> codes;
    std::optional<DeviceArray<uint8_t>> scales;
    std::optional<DeviceArray<float>> row_scales;
    std::optional<DeviceArray<float>> factor;
};

ExpertMatrix make_expert_matrix(Rng& rng, int rows, int cols, weights::ExpertFormat fmt, double sd) {
    ExpertMatrix m;
    m.rows = rows;
    m.cols = cols;
    m.fmt = fmt;
    const std::size_t n = static_cast<std::size_t>(k_e_alloc) * rows * cols;
    m.decoded.resize(n);

    if (fmt == weights::ExpertFormat::nvfp4) {
        std::vector<uint8_t> codes(n / 2), scales(n / 16);
        std::vector<float> factor(k_e_total, 0.0f);
        for (uint8_t& c : codes) c = static_cast<uint8_t>(rng.next());
        for (uint8_t& s : scales) s = f32_to_e4m3(static_cast<float>(rng.uniform(16.0, 448.0)));
        for (int e = 0; e < k_e_alloc; ++e) {
            factor[e] = static_cast<float>(rng.uniform(0.5, 1.5) * (sd / 0.03) * 0.002 / 448.0 * 64.0);
        }
        m.decoded_exact.resize(n);
        for (int e = 0; e < k_e_alloc; ++e) {
            for (int r = 0; r < rows; ++r) {
                const std::size_t row_idx = static_cast<std::size_t>(e) * rows + r;
                model::dequant_nvfp4_native_row_f32(
                    &codes[row_idx * (cols / 2)], &scales[row_idx * (cols / 16)], cols,
                    &m.decoded_exact[row_idx * cols], factor[e]);
                for (int c = 0; c < cols; ++c) {
                    m.decoded[row_idx * cols + c] =
                        round_bf16_f32(m.decoded_exact[row_idx * cols + c]);
                }
            }
        }
        m.codes.emplace(codes);
        m.scales.emplace(scales);
        m.factor.emplace(factor);
    } else if (fmt == weights::ExpertFormat::mxfp8) {
        std::vector<uint8_t> codes(n), scales(n / 32);
        for (uint8_t& c : codes) {
            c = static_cast<uint8_t>(rng.next());
            if ((c & 0x7Fu) == 0x7Fu) c ^= 1u;
        }
        for (uint8_t& s : scales) s = static_cast<uint8_t>(112 + (rng.next() % 6));
        for (std::size_t i = 0; i < n; ++i) {
            m.decoded[i] = round_bf16_f32(
                fp8_e4m3_to_f32(codes[i]) * std::ldexp(1.0f, static_cast<int>(scales[i / 32]) - 127));
        }
        m.codes.emplace(codes);
        m.scales.emplace(scales);
    } else if (fmt == weights::ExpertFormat::bf16) {
        std::vector<float> vals = randn_bf16(rng, n, sd);
        m.decoded = vals;
        const auto bf = to_bf16(vals);
        std::vector<uint8_t> raw(bf.size() * 2);
        std::memcpy(raw.data(), bf.data(), raw.size());
        m.codes.emplace(raw);
    } else if (fmt == weights::ExpertFormat::fp8_block) {
        SEPPIA_TEST_CHECK((rows % 128) == 0 && (cols % 128) == 0);
        const int r_blks = rows / 128;
        const int c_blks = cols / 128;
        std::vector<uint8_t> codes(n);
        std::vector<float> bscales(static_cast<std::size_t>(k_e_alloc) * r_blks * c_blks);
        for (std::size_t i = 0; i < n; ++i) {
            uint8_t c = static_cast<uint8_t>(rng.next());
            if ((c & 0x7Fu) == 0x7Fu) c ^= 1u;
            codes[i] = c;
        }
        for (int e = 0; e < k_e_alloc; ++e) {
            for (int rb = 0; rb < r_blks; ++rb) {
                for (int cb = 0; cb < c_blks; ++cb) {
                    const float sign = ((rb ^ cb) & 1) ? -1.0f : 1.0f;
                    const float step = ((rb + cb) & 1) ? 10.0f : 1.0f;
                    const std::size_t bi =
                        (static_cast<std::size_t>(e) * r_blks + rb) * c_blks + cb;
                    bscales[bi] =
                        sign * static_cast<float>(sd / 16.0 * rng.uniform(0.5, 1.5)) * step;
                }
            }
        }
        m.decoded_exact.resize(n);
        for (int e = 0; e < k_e_alloc; ++e) {
            for (int r = 0; r < rows; ++r) {
                const std::size_t row_idx = static_cast<std::size_t>(e) * rows + r;
                const int rb = r / 128;
                for (int c = 0; c < cols; ++c) {
                    const int cb = c / 128;
                    const std::size_t bi =
                        (static_cast<std::size_t>(e) * r_blks + rb) * c_blks + cb;
                    const float v = fp8_e4m3_to_f32(codes[row_idx * cols + c]) * bscales[bi];
                    m.decoded_exact[row_idx * cols + c] = v;
                    m.decoded[row_idx * cols + c] = round_bf16_f32(v);
                }
            }
        }
        m.codes.emplace(codes);
        m.row_scales.emplace(bscales);
    } else if (fmt == weights::ExpertFormat::fp8 || fmt == weights::ExpertFormat::int8) {
        const bool is_fp8 = fmt == weights::ExpertFormat::fp8;
        std::vector<uint8_t> codes(n);
        std::vector<float> rscales(static_cast<std::size_t>(k_e_alloc) * rows);
        for (uint8_t& c : codes) {
            if (is_fp8) {
                c = static_cast<uint8_t>(rng.next());
                if ((c & 0x7Fu) == 0x7Fu) c ^= 1u;
            } else {
                c = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(rng.next() % 255) - 127));
            }
        }
        const double denom = is_fp8 ? 16.0 : 64.0;
        for (float& rs : rscales) rs = static_cast<float>(sd / denom * rng.uniform(0.5, 1.5));
        for (std::size_t row_idx = 0; row_idx < rscales.size(); ++row_idx) {
            const float rs = rscales[row_idx];
            for (int c = 0; c < cols; ++c) {
                const uint8_t raw = codes[row_idx * cols + c];
                const float v = is_fp8 ? fp8_e4m3_to_f32(raw) : static_cast<float>(static_cast<int8_t>(raw));
                m.decoded[row_idx * cols + c] = round_bf16_f32(v * rs);
            }
        }
        m.codes.emplace(codes);
        m.row_scales.emplace(rscales);
    } else if (fmt == weights::ExpertFormat::q4_k) {
        const std::size_t row_bytes =
            weights::storage_bytes(weights::Storage::q4_k, static_cast<std::size_t>(cols)).value();
        std::vector<uint8_t> raw(static_cast<std::size_t>(k_e_alloc) * rows * row_bytes);
        for (int e = 0; e < k_e_alloc; ++e) {
            for (int r = 0; r < rows; ++r) {
                const std::size_t row_idx = static_cast<std::size_t>(e) * rows + r;
                uint8_t* rp = raw.data() + row_idx * row_bytes;
                for (int b = 0; b < cols / 256; ++b) {
                    kq::BlockQ4_K blk{};
                    blk.d = f32_to_f16(static_cast<float>(sd / 8.0 * rng.uniform(0.5, 1.5)));
                    blk.dmin = f32_to_f16(static_cast<float>(sd / 12.0 * rng.uniform(0.2, 1.0)));
                    for (uint8_t& sc : blk.scales) sc = static_cast<uint8_t>(rng.next() & 0xFFu);
                    for (uint8_t& q : blk.qs) q = static_cast<uint8_t>(rng.next() & 0xFFu);
                    std::memcpy(rp + b * sizeof(blk), &blk, sizeof(blk));
                }
                model::dequant_row_f32(weights::Storage::q4_k, rp, cols, &m.decoded[row_idx * cols]);
                for (int c = 0; c < cols; ++c) {
                    m.decoded[row_idx * cols + c] = round_bf16_f32(m.decoded[row_idx * cols + c]);
                }
            }
        }
        m.codes.emplace(raw);
    } else if (fmt == weights::ExpertFormat::iq4_nl) {
        const std::size_t row_bytes =
            weights::storage_bytes(weights::Storage::iq4_nl, static_cast<std::size_t>(cols)).value();
        std::vector<uint8_t> raw(static_cast<std::size_t>(k_e_alloc) * rows * row_bytes);
        for (int e = 0; e < k_e_alloc; ++e) {
            for (int r = 0; r < rows; ++r) {
                const std::size_t row_idx = static_cast<std::size_t>(e) * rows + r;
                uint8_t* rp = raw.data() + row_idx * row_bytes;
                for (int b = 0; b < cols / 32; ++b) {
                    kq::BlockIQ4_NL blk{};
                    blk.d = f32_to_f16(static_cast<float>(sd / 64.0 * rng.uniform(0.5, 1.5)));
                    for (uint8_t& q : blk.qs) q = static_cast<uint8_t>(rng.next() & 0xFFu);
                    std::memcpy(rp + b * sizeof(blk), &blk, sizeof(blk));
                }
                model::dequant_row_f32(weights::Storage::iq4_nl, rp, cols, &m.decoded[row_idx * cols]);
                for (int c = 0; c < cols; ++c) {
                    m.decoded[row_idx * cols + c] = round_bf16_f32(m.decoded[row_idx * cols + c]);
                }
            }
        }
        m.codes.emplace(raw);
    } else if (fmt == weights::ExpertFormat::iq4_xs) {
        const std::size_t row_bytes =
            weights::storage_bytes(weights::Storage::iq4_xs, static_cast<std::size_t>(cols)).value();
        std::vector<uint8_t> raw(static_cast<std::size_t>(k_e_alloc) * rows * row_bytes);
        for (int e = 0; e < k_e_alloc; ++e) {
            for (int r = 0; r < rows; ++r) {
                const std::size_t row_idx = static_cast<std::size_t>(e) * rows + r;
                uint8_t* rp = raw.data() + row_idx * row_bytes;
                for (int b = 0; b < cols / 256; ++b) {
                    kq::BlockIQ4_XS blk{};
                    blk.d = f32_to_f16(static_cast<float>(sd / 128.0 * rng.uniform(0.5, 1.5)));
                    blk.scales_h = static_cast<uint16_t>(rng.next() & 0xFFFFu);
                    for (uint8_t& sl : blk.scales_l) sl = static_cast<uint8_t>(rng.next() & 0xFFu);
                    for (uint8_t& q : blk.qs) q = static_cast<uint8_t>(rng.next() & 0xFFu);
                    std::memcpy(rp + b * sizeof(blk), &blk, sizeof(blk));
                }
                model::dequant_row_f32(weights::Storage::iq4_xs, rp, cols, &m.decoded[row_idx * cols]);
                for (int c = 0; c < cols; ++c) {
                    m.decoded[row_idx * cols + c] = round_bf16_f32(m.decoded[row_idx * cols + c]);
                }
            }
        }
        m.codes.emplace(raw);
    } else if (fmt == weights::ExpertFormat::q5_k) {
        const std::size_t row_bytes =
            weights::storage_bytes(weights::Storage::q5_k, static_cast<std::size_t>(cols)).value();
        std::vector<uint8_t> raw(static_cast<std::size_t>(k_e_alloc) * rows * row_bytes);
        for (int e = 0; e < k_e_alloc; ++e) {
            for (int r = 0; r < rows; ++r) {
                const std::size_t row_idx = static_cast<std::size_t>(e) * rows + r;
                uint8_t* rp = raw.data() + row_idx * row_bytes;
                for (int b = 0; b < cols / 256; ++b) {
                    kq::BlockQ5_K blk{};
                    blk.d = f32_to_f16(static_cast<float>(sd / 16.0 * rng.uniform(0.5, 1.5)));
                    blk.dmin = f32_to_f16(static_cast<float>(sd / 12.0 * rng.uniform(0.2, 1.0)));
                    for (uint8_t& sc : blk.scales) sc = static_cast<uint8_t>(rng.next() & 0xFFu);
                    for (uint8_t& h : blk.qh) h = static_cast<uint8_t>(rng.next() & 0xFFu);
                    for (uint8_t& q : blk.qs) q = static_cast<uint8_t>(rng.next() & 0xFFu);
                    std::memcpy(rp + b * sizeof(blk), &blk, sizeof(blk));
                }
                model::dequant_row_f32(weights::Storage::q5_k, rp, cols, &m.decoded[row_idx * cols]);
                for (int c = 0; c < cols; ++c) {
                    m.decoded[row_idx * cols + c] = round_bf16_f32(m.decoded[row_idx * cols + c]);
                }
            }
        }
        m.codes.emplace(raw);
    } else if (fmt == weights::ExpertFormat::q6_k) {
        const std::size_t row_bytes =
            weights::storage_bytes(weights::Storage::q6_k, static_cast<std::size_t>(cols)).value();
        std::vector<uint8_t> raw(static_cast<std::size_t>(k_e_alloc) * rows * row_bytes);
        for (int e = 0; e < k_e_alloc; ++e) {
            for (int r = 0; r < rows; ++r) {
                const std::size_t row_idx = static_cast<std::size_t>(e) * rows + r;
                uint8_t* rp = raw.data() + row_idx * row_bytes;
                for (int b = 0; b < cols / 256; ++b) {
                    kq::BlockQ6_K blk{};
                    for (uint8_t& q : blk.ql) q = static_cast<uint8_t>(rng.next() & 0xFFu);
                    for (uint8_t& h : blk.qh) h = static_cast<uint8_t>(rng.next() & 0xFFu);
                    for (int8_t& sc : blk.scales) sc = static_cast<int8_t>(rng.next() & 0xFFu);
                    blk.d = f32_to_f16(static_cast<float>(sd / 128.0 * rng.uniform(0.5, 1.5)));
                    std::memcpy(rp + b * sizeof(blk), &blk, sizeof(blk));
                }
                model::dequant_row_f32(weights::Storage::q6_k, rp, cols, &m.decoded[row_idx * cols]);
                for (int c = 0; c < cols; ++c) {
                    m.decoded[row_idx * cols + c] = round_bf16_f32(m.decoded[row_idx * cols + c]);
                }
            }
        }
        m.codes.emplace(raw);
    } else {
        const std::size_t row_bytes =
            weights::storage_bytes(weights::Storage::q8_0, static_cast<std::size_t>(cols)).value();
        std::vector<uint8_t> raw(static_cast<std::size_t>(k_e_alloc) * rows * row_bytes);
        for (int e = 0; e < k_e_alloc; ++e) {
            for (int r = 0; r < rows; ++r) {
                const std::size_t row_idx = static_cast<std::size_t>(e) * rows + r;
                uint8_t* rp = raw.data() + row_idx * row_bytes;
                for (int b = 0; b < cols / 32; ++b) {
                    kq::BlockQ8_0 blk{};
                    blk.d = f32_to_f16(static_cast<float>(sd / 64.0 * rng.uniform(0.5, 1.5)));
                    for (int j = 0; j < 32; ++j) {
                        blk.qs[j] = static_cast<int8_t>(static_cast<int>(rng.next() % 255) - 127);
                    }
                    std::memcpy(rp + b * sizeof(blk), &blk, sizeof(blk));
                }
                model::dequant_row_f32(weights::Storage::q8_0, rp, cols, &m.decoded[row_idx * cols]);
                for (int c = 0; c < cols; ++c) {
                    m.decoded[row_idx * cols + c] = round_bf16_f32(m.decoded[row_idx * cols + c]);
                }
            }
        }
        m.codes.emplace(raw);
    }
    return m;
}

weights::Expert make_expert_desc(const ExpertMatrix& w13, const ExpertMatrix& w2,
                                 weights::GateUpLayout layout) {
    weights::Expert e{};
    e.w13 = w13.codes->get();
    e.w13_scale = w13.scales ? static_cast<const void*>(w13.scales->get())
                             : (w13.row_scales ? static_cast<const void*>(w13.row_scales->get()) : nullptr);
    e.w13_factor = w13.factor ? w13.factor->get() : nullptr;
    e.w2 = w2.codes->get();
    e.w2_scale = w2.scales ? static_cast<const void*>(w2.scales->get())
                           : (w2.row_scales ? static_cast<const void*>(w2.row_scales->get()) : nullptr);
    e.w2_factor = w2.factor ? w2.factor->get() : nullptr;
    e.w13_format = w13.fmt;
    e.w2_format = w2.fmt;
    e.gate_up = layout;
    return e;
}

std::vector<int32_t> make_routing(Rng& rng, int m, int top_k = k_topk, int e_pool = k_e_alloc) {
    std::vector<int32_t> idx;
    idx.reserve(static_cast<std::size_t>(m) * top_k);
    for (int i = 0; i < m; ++i) {
        std::vector<int> p(e_pool);
        std::iota(p.begin(), p.end(), 0);
        for (int k = e_pool - 1; k > 0; --k) {
            std::swap(p[k], p[rng.next() % static_cast<uint64_t>(k + 1)]);
        }
        idx.insert(idx.end(), p.begin(), p.begin() + top_k);
    }
    return idx;
}

bool test_dequant(const GpuContext& ctx, const ExpertMatrix& w) {
    if (w.fmt != weights::ExpertFormat::nvfp4 && w.fmt != weights::ExpertFormat::mxfp8 &&
        w.fmt != weights::ExpertFormat::fp8_block) {
        return true;
    }
    const std::vector<int32_t> experts = {k_e_alloc - 1, 0, 3};
    DeviceArray<int32_t> de(experts);
    DeviceArray<uint16_t> out(experts.size() * w.rows * w.cols);
    CUDA_CHECK(cudaMemsetAsync(out.get(), 0xFF, out.bytes(), ctx.stream.get()));
    const void* scales_ptr =
        w.scales ? static_cast<const void*>(w.scales->get())
                 : (w.row_scales ? static_cast<const void*>(w.row_scales->get()) : nullptr);
    moe::dequant_experts(w.codes->get(), scales_ptr, w.factor ? w.factor->get() : nullptr,
                         de.get(), static_cast<int>(experts.size()), w.rows, w.cols, w.fmt,
                         out.get(), ctx.stream.get());
    ctx.sync();
    const auto got = bf16_download(out);
    std::size_t bad = 0;
    for (std::size_t s = 0; s < experts.size(); ++s) {
        for (std::size_t i = 0; i < static_cast<std::size_t>(w.rows) * w.cols; ++i) {
            const float want = w.decoded[static_cast<std::size_t>(experts[s]) * w.rows * w.cols + i];
            if (got[s * w.rows * w.cols + i] != want) ++bad;
        }
    }
    std::printf("%s dequant_experts %.*s [%d, %d]: %zu mismatches\n", bad == 0 ? "PASS" : "FAIL",
                static_cast<int>(weights::name_of(w.fmt).size()), weights::name_of(w.fmt).data(),
                w.rows, w.cols, bad);
    return bad == 0;
}

bool test_decode_up_down(const GpuContext& ctx, Rng& rng, const ExpertMatrix& w13,
                         const ExpertMatrix& w2, weights::GateUpLayout layout, int m,
                         gpu::MoeDownPath down_path, int sms_override = 0,
                         std::optional<gpu::MoeMmaPath> mma_override = std::nullopt) {
    const weights::Expert ex = make_expert_desc(w13, w2, layout);
    const std::vector<float> x = randn_bf16(rng, static_cast<std::size_t>(m) * k_h, 1.0);
    const std::vector<int32_t> idx = make_routing(rng, m);
    DeviceArray<uint16_t> dx(to_bf16(x)), dact(static_cast<std::size_t>(m) * k_topk * k_i);
    DeviceArray<int32_t> didx(idx);

    gpu::Facts facts = ctx.facts;
    if (sms_override > 0) facts.sms = sms_override;
    gpu::Paths up_paths = ctx.paths;
    if (mma_override.has_value()) up_paths.moe_mma = *mma_override;
    const moe::LaunchPolicy up_policy = nn::moe_policy(facts, up_paths);
    moe::up(dx.get(), m, didx.get(), ex, dact.get(), up_policy, ctx.stream.get());
    ctx.sync();

    const bool split = (layout == weights::GateUpLayout::split);
    const auto got_act = bf16_download(dact);
    std::vector<double> ref_act(static_cast<std::size_t>(m) * k_topk * k_i), rnd_act(ref_act.size());
    const auto& w13_ref =
        (w13.fmt == weights::ExpertFormat::nvfp4 && !w13.decoded_exact.empty() &&
         ((m == 1 && !split) || up_policy.block_scaled_mma))
            ? w13.decoded_exact
            : w13.decoded;
    for (int mi = 0; mi < m; ++mi) {
        for (int k = 0; k < k_topk; ++k) {
            const int e = idx[static_cast<std::size_t>(mi) * k_topk + k];
            for (int i = 0; i < k_i; ++i) {
                const int gr = split ? i : (2 * i);
                const int ur = split ? (k_i + i) : (2 * i + 1);
                const float* grow = &w13_ref[(static_cast<std::size_t>(e) * 2 * k_i + gr) * k_h];
                const float* urow = &w13_ref[(static_cast<std::size_t>(e) * 2 * k_i + ur) * k_h];
                double g = 0.0, u = 0.0;
                for (int h = 0; h < k_h; ++h) {
                    const double xv = x[static_cast<std::size_t>(mi) * k_h + h];
                    g += static_cast<double>(grow[h]) * xv;
                    u += static_cast<double>(urow[h]) * xv;
                }
                const std::size_t o = (static_cast<std::size_t>(mi) * k_topk + k) * k_i + i;
                const auto [g0, g1] = bf16_tie_pair(g);
                const auto [u0, u1] = bf16_tie_pair(u);
                const double base = swiglu_ref(g, u);
                double best = base;
                double best_d = std::fabs(static_cast<double>(got_act[o]) - base);
                for (double gv : {g0, g1}) {
                    for (double uv : {u0, u1}) {
                        const double cand = swiglu_vals(gv, uv);
                        const double d = std::fabs(static_cast<double>(got_act[o]) - cand);
                        if (d < best_d) {
                            best_d = d;
                            best = cand;
                        }
                    }
                }
                ref_act[o] = best;
                rnd_act[o] = rbf(base);
            }
        }
    }
    const bool up_8bit =
        w13.fmt == weights::ExpertFormat::q4_k || w13.fmt == weights::ExpertFormat::iq4_xs;
    char what[96];
    std::snprintf(what, sizeof(what), "moe::up %.*s/%s M=%d",
                  static_cast<int>(weights::name_of(w13.fmt).size()),
                  weights::name_of(w13.fmt).data(), split ? "split" : "interleaved", m);
    bool ok = true;
    if (up_8bit) {
        const double l2 = rel_l2(got_act, ref_act);
        const bool pass = std::isfinite(l2) && l2 < 0.02;
        std::printf("%s %s (8bit): rel_l2=%.5f (bar=0.02)\n", pass ? "PASS" : "FAIL", what, l2);
        ok &= pass;
    } else {
        ok &= OracleCheck{what, 1.0 / 64.0, 2e-3, 0.02}(got_act, ref_act, &rnd_act);
    }

    const std::vector<float> act2 = randn_bf16(rng, static_cast<std::size_t>(m) * k_topk * k_i, 0.5);
    std::vector<float> wts(static_cast<std::size_t>(m) * k_topk);
    for (float& v : wts) v = static_cast<float>(rng.uniform(0.2, 2.0));
    const std::vector<float> cw = randn(rng, static_cast<std::size_t>(k_h) * 4, 0.5);
    const std::vector<float> st0 = randn_bf16(rng, static_cast<std::size_t>(3) * k_h, 0.3);

    DeviceArray<uint16_t> dact2(to_bf16(act2));
    DeviceArray<float> dwts(wts), dcw(cw), dst(st0), dout(static_cast<std::size_t>(m) * k_h),
        dhist(static_cast<std::size_t>(m) * k_h);

    gpu::Paths p = up_paths;
    p.moe_down_nvfp4 = down_path;
    p.moe_down_mxfp8 = down_path;
    const moe::LaunchPolicy down_policy = nn::moe_policy(facts, p);
    const moe::WorkspaceBytes wb = moe::workspace_bytes(down_policy, 8, 256);
    DeviceArray<uint8_t> scratch(wb.scratch_bytes);
    DeviceArray<uint32_t> counters(wb.counter_bytes / sizeof(uint32_t));
    moe::Workspace ws{scratch.get(), scratch.bytes(), counters.get(), counters.bytes()};

    moe::down(dact2.get(), m, didx.get(), dwts.get(), ex, dcw.get(), dst.get(), dout.get(),
              dhist.get(), ws, down_policy, ctx.stream.get());
    ctx.sync();

    const auto got_hist = dhist.download();
    const auto got_out = dout.download();
    const auto got_st = dst.download();

    const auto& w2_ref =
        (w2.fmt == weights::ExpertFormat::nvfp4 && !w2.decoded_exact.empty() &&
         (m == 1 || down_policy.block_scaled_mma))
            ? w2.decoded_exact
            : w2.decoded;
    std::vector<double> ref_hist(got_hist.size()), rnd_hist(got_hist.size());
    for (int mi = 0; mi < m; ++mi) {
        for (int c = 0; c < k_h; ++c) {
            double sum = 0.0;
            double sum_lo = 0.0;
            double sum_hi = 0.0;
            for (int k = 0; k < k_topk; ++k) {
                const int e = idx[static_cast<std::size_t>(mi) * k_topk + k];
                const float* row = &w2_ref[(static_cast<std::size_t>(e) * k_h + c) * k_i];
                double y = 0.0;
                for (int i = 0; i < k_i; ++i) {
                    y += static_cast<double>(row[i]) * act2[(static_cast<std::size_t>(mi) * k_topk + k) * k_i + i];
                }
                const double w = static_cast<double>(wts[static_cast<std::size_t>(mi) * k_topk + k]);
                const auto [y0, y1] = bf16_tie_pair(y);
                sum += w * rbf(y);
                sum_lo += std::min(w * y0, w * y1);
                sum_hi += std::max(w * y0, w * y1);
            }
            const std::size_t o = static_cast<std::size_t>(mi) * k_h + c;
            ref_hist[o] = std::clamp(static_cast<double>(got_hist[o]), sum_lo, sum_hi);
            rnd_hist[o] = rbf(sum);
        }
    }
    const bool down_8bit =
        w2.fmt == weights::ExpertFormat::q4_k || w2.fmt == weights::ExpertFormat::iq4_xs;
    std::snprintf(what, sizeof(what), "moe::down %.*s M=%d (%s)",
                  static_cast<int>(weights::name_of(w2.fmt).size()),
                  weights::name_of(w2.fmt).data(), m,
                  down_path == gpu::MoeDownPath::split_k ? "split_k" : "persistent");
    if (down_8bit) {
        const double l2 = rel_l2(got_hist, ref_hist);
        const bool pass = std::isfinite(l2) && l2 < 0.02;
        std::printf("%s %s (8bit): rel_l2=%.5f (bar=0.02)\n", pass ? "PASS" : "FAIL", what, l2);
        ok &= pass;
    } else {
        ok &= OracleCheck{what, 1.0 / 64.0, 1e-4, 0.02}(got_hist, ref_hist, &rnd_hist);
    }

    std::vector<double> ref_out(got_out.size()), ref_st(got_st.size());
    for (int c = 0; c < k_h; ++c) {
        std::vector<double> ext(m + 3);
        for (int j = 0; j < 3; ++j) ext[j] = st0[static_cast<std::size_t>(j) * k_h + c];
        for (int mi = 0; mi < m; ++mi) ext[3 + mi] = got_hist[static_cast<std::size_t>(mi) * k_h + c];
        for (int mi = 0; mi < m; ++mi) {
            double a = 0.0;
            for (int j = 0; j < 4; ++j) a += static_cast<double>(cw[static_cast<std::size_t>(c) * 4 + j]) * ext[mi + j];
            ref_out[static_cast<std::size_t>(mi) * k_h + c] = (a + ext[mi + 3]) / std::sqrt(5.0);
        }
        for (int j = 0; j < 3; ++j) ref_st[static_cast<std::size_t>(j) * k_h + c] = ext[m + j];
    }
    double big = 0.0;
    for (float v : got_hist) big = std::max(big, static_cast<double>(std::fabs(v)));
    for (float v : st0) big = std::max(big, static_cast<double>(std::fabs(v)));
    ok &= OracleCheck{"moe::down conv_out", 1e-5, 4e-7 * big + 1e-6, 1.0}(got_out, ref_out);
    ok &= OracleCheck{"moe::down conv_state", 0.0, 0.0, 0.0}(got_st, ref_st);
    return ok;
}

bool test_prefill_moe(const GpuContext& ctx, Rng& rng, const ExpertMatrix& w13,
                      const ExpertMatrix& w2, weights::GateUpLayout layout, int tokens) {
    const weights::Expert ex = make_expert_desc(w13, w2, layout);
    std::vector<float> logits(static_cast<std::size_t>(tokens) * k_e_total);
    std::vector<float> bias(k_e_total);
    for (float& v : logits) v = static_cast<float>(rng.normal() * 2.0);
    for (int e = 0; e < k_e_total; ++e) {
        bias[e] = (e < k_e_alloc) ? static_cast<float>(rng.uniform(-0.1, 0.1)) : -1e30f;
    }
    const std::vector<float> x = randn_bf16(rng, static_cast<std::size_t>(tokens) * k_h, 1.0);

    DeviceArray<float> d_logits(logits), d_bias(bias), d_wts(static_cast<std::size_t>(tokens) * k_topk);
    DeviceArray<int32_t> d_idx(static_cast<std::size_t>(tokens) * k_topk), d_counts(k_e_total);
    DeviceArray<uint16_t> d_x(to_bf16(x)), d_act(static_cast<std::size_t>(tokens) * k_topk * k_i),
        d_down(static_cast<std::size_t>(tokens) * k_topk * k_h),
        d_out(static_cast<std::size_t>(tokens) * k_h);

    const moe::WorkspaceBytes wb = moe::workspace_bytes(nn::moe_policy(ctx.facts, ctx.paths), 8, tokens);
    DeviceArray<uint8_t> scratch(wb.scratch_bytes);
    DeviceArray<uint32_t> counters(wb.counter_bytes / sizeof(uint32_t));
    moe::Workspace ws{scratch.get(), scratch.bytes(), counters.get(), counters.bytes()};
    const moe::RouteWork work = moe::bind_route_work(ws, tokens);

    moe::topk(d_logits.get(), d_bias.get(), tokens, d_idx.get(), d_wts.get(), d_counts.get(),
              ctx.stream.get());
    moe::route(d_idx.get(), tokens, work, ctx.stream.get());
    moe::wgemm_gate_up(ex, d_x.get(), tokens, work, d_act.get(), nn::moe_policy(ctx.facts), ctx.stream.get());
    moe::wgemm_down(ex, d_act.get(), tokens, work, d_down.get(), nn::moe_policy(ctx.facts), ctx.stream.get());
    moe::combine(d_down.get(), d_wts.get(), tokens, d_out.get(), ctx.stream.get());
    ctx.sync();

    const auto idx = d_idx.download();
    const auto wts = d_wts.download();
    bool ok = true;

    for (int t = 0; t < tokens; ++t) {
        std::vector<int> order(k_e_total);
        std::iota(order.begin(), order.end(), 0);
        std::vector<double> s(k_e_total);
        for (int e = 0; e < k_e_total; ++e) {
            s[e] = 1.0 / (1.0 + std::exp(-static_cast<double>(logits[static_cast<std::size_t>(t) * k_e_total + e])));
        }
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return s[a] + bias[a] > s[b] + bias[b]; });
        double sum = 0.0;
        for (int k = 0; k < k_topk; ++k) sum += s[order[k]];
        for (int k = 0; k < k_topk; ++k) {
            if (idx[static_cast<std::size_t>(t) * k_topk + k] != order[k]) ok = false;
            const double ref_w = s[order[k]] / (sum + 1e-20) * 8.0;
            if (std::fabs(wts[static_cast<std::size_t>(t) * k_topk + k] - ref_w) > 1e-5 * ref_w + 1e-7) ok = false;
        }
    }

    int nt = 0;
    CUDA_CHECK(cudaMemcpy(&nt, work.tiles_n, sizeof(int32_t), cudaMemcpyDeviceToHost));
    std::vector<moe::TileDesc> tiles(static_cast<std::size_t>(nt));
    if (nt > 0) CUDA_CHECK(cudaMemcpy(tiles.data(), work.tiles, tiles.size() * sizeof(moe::TileDesc), cudaMemcpyDeviceToHost));
    std::vector<int32_t> ptok(static_cast<std::size_t>(tokens) * k_topk), pdst(static_cast<std::size_t>(tokens) * k_topk);
    CUDA_CHECK(cudaMemcpy(ptok.data(), work.pair_token, ptok.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(pdst.data(), work.pair_dst, pdst.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

    std::vector<int> seen(static_cast<std::size_t>(tokens) * k_topk, 0);
    int covered = 0;
    for (const auto& tl : tiles) {
        covered += tl.pairs;
        if (tl.pairs <= 0 || tl.pairs > work.tile_rows) ok = false;
        for (int r = 0; r < tl.pairs; ++r) {
            const int pp = tl.pair_begin + r;
            const int dst = pdst[pp];
            if (dst / k_topk != ptok[pp] || idx[dst] != tl.expert) ok = false;
            ++seen[dst];
        }
    }
    for (int v : seen) if (v != 1) ok = false;
    if (covered != tokens * k_topk) ok = false;

    const auto act_g = bf16_download(d_act);
    const auto down_g = bf16_download(d_down);
    const auto out_g = bf16_download(d_out);

    std::vector<int> pos_of(static_cast<std::size_t>(tokens) * k_topk);
    for (int pp = 0; pp < tokens * k_topk; ++pp) pos_of[pdst[pp]] = pp;

    const bool split = (layout == weights::GateUpLayout::split);
    std::vector<float> got_a, got_d;
    std::vector<double> ref_a, ref_d;
    for (int t = 0; t < tokens; t += 17) {
        for (int k = 0; k < k_topk; ++k) {
            const int dst = t * k_topk + k;
            const int e = idx[dst];
            const int pp = pos_of[dst];
            for (int i = 0; i < k_i; i += 19) {
                double g = 0.0, u = 0.0;
                const int gr = split ? i : (2 * i);
                const int ur = split ? (k_i + i) : (2 * i + 1);
                const float* grow = &w13.decoded[(static_cast<std::size_t>(e) * 2 * k_i + gr) * k_h];
                const float* urow = &w13.decoded[(static_cast<std::size_t>(e) * 2 * k_i + ur) * k_h];
                for (int c = 0; c < k_h; ++c) {
                    const double xv = x[static_cast<std::size_t>(t) * k_h + c];
                    g += static_cast<double>(grow[c]) * xv;
                    u += static_cast<double>(urow[c]) * xv;
                }
                ref_a.push_back(swiglu_ref(g, u));
                got_a.push_back(act_g[static_cast<std::size_t>(pp) * k_i + i]);
            }
            for (int n = 0; n < k_h; n += 31) {
                double acc = 0.0;
                const float* drow = &w2.decoded[(static_cast<std::size_t>(e) * k_h + n) * k_i];
                for (int c = 0; c < k_i; ++c) {
                    acc += static_cast<double>(drow[c]) * act_g[static_cast<std::size_t>(pp) * k_i + c];
                }
                ref_d.push_back(acc);
                got_d.push_back(down_g[static_cast<std::size_t>(dst) * k_h + n]);
            }
        }
    }
    char what[96];
    std::snprintf(what, sizeof(what), "wgemm_gate_up %.*s/%s T=%d",
                  static_cast<int>(weights::name_of(w13.fmt).size()),
                  weights::name_of(w13.fmt).data(), split ? "split" : "interleaved", tokens);
    ok &= OracleCheck{what, 1.0 / 64.0, 2e-3, 1.0}(got_a, ref_a);
    std::snprintf(what, sizeof(what), "wgemm_down %.*s T=%d",
                  static_cast<int>(weights::name_of(w2.fmt).size()),
                  weights::name_of(w2.fmt).data(), tokens);
    ok &= OracleCheck{what, 1.0 / 64.0, 1e-3, 1.0}(got_d, ref_d);

    std::vector<double> ref_comb(static_cast<std::size_t>(tokens) * k_h);
    for (int t = 0; t < tokens; ++t) {
        for (int c = 0; c < k_h; ++c) {
            float acc = 0.0f;
            for (int k = 0; k < k_topk; ++k) {
                const float p = down_g[(static_cast<std::size_t>(t) * k_topk + k) * k_h + c] *
                                wts[static_cast<std::size_t>(t) * k_topk + k];
                acc = (k == 0) ? p : (acc + p);
            }
            ref_comb[static_cast<std::size_t>(t) * k_h + c] = rbf(acc);
        }
    }
    ok &= OracleCheck{"moe::combine", 0.0, 0.0, 0.0}(out_g, ref_comb);
    return ok;
}


enum class PrefillQuant { fp8, int8 };

bool test_prefill_moe_quant(const GpuContext& ctx, Rng& rng, const ExpertMatrix& w13,
                            const ExpertMatrix& w2, int tokens, PrefillQuant mode) {
    const bool is_fp8 = (mode == PrefillQuant::fp8);
    const bool supported =
        is_fp8 ? (moe::wgemm_fp8_supported(w13.fmt, weights::GateUpLayout::interleaved, true, nn::moe_policy(ctx.facts)) &&
                  moe::wgemm_fp8_supported(w2.fmt, weights::GateUpLayout::interleaved, false, nn::moe_policy(ctx.facts)))
               : (moe::wgemm_int8_supported(w13.fmt, weights::GateUpLayout::interleaved, true, nn::moe_policy(ctx.facts)) &&
                  moe::wgemm_int8_supported(w2.fmt, weights::GateUpLayout::interleaved, false, nn::moe_policy(ctx.facts)));
    if (!supported) return true;

    const weights::Expert ex = make_expert_desc(w13, w2, weights::GateUpLayout::interleaved);
    std::vector<float> logits(static_cast<std::size_t>(tokens) * k_e_total);
    std::vector<float> bias(k_e_total);
    for (float& v : logits) v = static_cast<float>(rng.normal() * 2.0);
    for (int e = 0; e < k_e_total; ++e) {
        bias[e] = (e < k_e_alloc) ? static_cast<float>(rng.uniform(-0.1, 0.1)) : -1e30f;
    }
    const std::vector<float> x = randn_bf16(rng, static_cast<std::size_t>(tokens) * k_h, 1.0);

    DeviceArray<float> d_logits(logits), d_bias(bias), d_wts(static_cast<std::size_t>(tokens) * k_topk);
    DeviceArray<int32_t> d_idx(static_cast<std::size_t>(tokens) * k_topk), d_counts(k_e_total);
    DeviceArray<uint16_t> d_x(to_bf16(x)), d_act(static_cast<std::size_t>(tokens) * k_topk * k_i),
        d_down(static_cast<std::size_t>(tokens) * k_topk * k_h);
    DeviceArray<float> d_x_scales(static_cast<std::size_t>(tokens)),
        d_act_scales(static_cast<std::size_t>(tokens) * k_topk);

    const moe::WorkspaceBytes wb = moe::workspace_bytes(nn::moe_policy(ctx.facts, ctx.paths), 8, tokens);
    DeviceArray<uint8_t> scratch(wb.scratch_bytes);
    DeviceArray<uint32_t> counters(wb.counter_bytes / sizeof(uint32_t));
    moe::Workspace ws{scratch.get(), scratch.bytes(), counters.get(), counters.bytes()};
    const moe::RouteWork work = moe::bind_route_work(ws, tokens);

    moe::topk(d_logits.get(), d_bias.get(), tokens, d_idx.get(), d_wts.get(), d_counts.get(),
              ctx.stream.get());
    moe::route(d_idx.get(), tokens, work, ctx.stream.get());

    std::vector<double> x_q_vals(static_cast<std::size_t>(tokens) * k_h);
    std::vector<double> act_q_vals(static_cast<std::size_t>(tokens) * k_topk * k_i);
    if (is_fp8) {
        DeviceArray<uint8_t> d_x_q(x_q_vals.size()), d_act_q(act_q_vals.size());
        moe::quantize_fp8(d_x.get(), tokens, k_h, d_x_q.get(), d_x_scales.get(), ctx.stream.get());
        moe::wgemm_gate_up_fp8(ex, d_x_q.get(), d_x_scales.get(), tokens, work, d_act.get(),
                               nn::moe_policy(ctx.facts), ctx.stream.get());
        moe::quantize_fp8(d_act.get(), tokens * k_topk, k_i, d_act_q.get(), d_act_scales.get(),
                          ctx.stream.get());
        moe::wgemm_down_fp8(ex, d_act_q.get(), d_act_scales.get(), tokens, work, d_down.get(),
                            nn::moe_policy(ctx.facts), ctx.stream.get());
        ctx.sync();
        const auto h_x = d_x_q.download();
        const auto h_act = d_act_q.download();
        for (std::size_t i = 0; i < h_x.size(); ++i) x_q_vals[i] = fp8_e4m3_to_f32(h_x[i]);
        for (std::size_t i = 0; i < h_act.size(); ++i) act_q_vals[i] = fp8_e4m3_to_f32(h_act[i]);
    } else {
        DeviceArray<int8_t> d_x_q(x_q_vals.size()), d_act_q(act_q_vals.size());
        moe::quantize_int8(d_x.get(), tokens, k_h, d_x_q.get(), d_x_scales.get(), ctx.stream.get());
        moe::wgemm_gate_up_int8(ex, d_x_q.get(), d_x_scales.get(), tokens, work, d_act.get(),
                                nn::moe_policy(ctx.facts), ctx.stream.get());
        moe::quantize_int8(d_act.get(), tokens * k_topk, k_i, d_act_q.get(), d_act_scales.get(),
                           ctx.stream.get());
        moe::wgemm_down_int8(ex, d_act_q.get(), d_act_scales.get(), tokens, work, d_down.get(),
                             nn::moe_policy(ctx.facts), ctx.stream.get());
        ctx.sync();
        const auto h_x = d_x_q.download();
        const auto h_act = d_act_q.download();
        for (std::size_t i = 0; i < h_x.size(); ++i) x_q_vals[i] = static_cast<double>(h_x[i]);
        for (std::size_t i = 0; i < h_act.size(); ++i) act_q_vals[i] = static_cast<double>(h_act[i]);
    }

    const auto idx = d_idx.download();
    const auto x_sc = d_x_scales.download();
    const auto act_sc = d_act_scales.download();
    const auto act_g = bf16_download(d_act);
    const auto down_g = bf16_download(d_down);

    std::vector<int32_t> pdst(static_cast<std::size_t>(tokens) * k_topk);
    CUDA_CHECK(cudaMemcpy(pdst.data(), work.pair_dst, pdst.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    std::vector<int> pos_of(static_cast<std::size_t>(tokens) * k_topk);
    for (int pp = 0; pp < tokens * k_topk; ++pp) pos_of[pdst[pp]] = pp;

    bool ok = true;
    const float inv_qmax = is_fp8 ? (1.0f / 448.0f) : (1.0f / 127.0f);
    for (int t = 0; t < tokens; t += 17) {
        float amax = 0.0f;
        for (int c = 0; c < k_h; ++c) amax = std::max(amax, std::fabs(x[static_cast<std::size_t>(t) * k_h + c]));
        const float ref_s = amax * inv_qmax;
        if (std::fabs(x_sc[t] - ref_s) > 1e-6f * ref_s + 1e-7f) ok = false;
    }

    const auto w13_codes = w13.codes->download();
    const auto w13_scales = w13.scales->download();
    const auto w13_factor = w13.factor ? w13.factor->download() : std::vector<float>{};
    const auto w2_codes = w2.codes->download();
    const auto w2_scales = w2.scales->download();
    const auto w2_factor = w2.factor ? w2.factor->download() : std::vector<float>{};

    constexpr float k_e2m1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    auto row_exact = [&](const std::vector<uint8_t>& codes, const std::vector<uint8_t>& scales,
                         const std::vector<float>& factor, weights::ExpertFormat fmt, int rows,
                         int cols, int e, int r, std::vector<double>& out_raw,
                         std::vector<double>& out_q) {
        out_raw.resize(static_cast<std::size_t>(cols));
        out_q.resize(static_cast<std::size_t>(cols));
        const std::size_t row_idx = static_cast<std::size_t>(e) * rows + r;
        if (fmt == weights::ExpertFormat::nvfp4) {
            std::vector<float> tmp(static_cast<std::size_t>(cols));
            model::dequant_nvfp4_native_row_f32(&codes[row_idx * (cols / 2)],
                                                &scales[row_idx * (cols / 16)], cols, tmp.data(),
                                                factor[e]);
            for (int c = 0; c < cols; ++c) out_raw[c] = tmp[c];
            const uint8_t* rc = &codes[row_idx * (cols / 2)];
            const uint8_t* rs = &scales[row_idx * (cols / 16)];
            const int grp_cols = is_fp8 ? 32 : 64;
            const int grp_blks = grp_cols / 16;
            const float target = is_fp8 ? 64.0f : 20.0f;
            for (int g0 = 0; g0 < cols; g0 += grp_cols) {
                uint8_t sb_max = 0;
                for (int b = 0; b < grp_blks; ++b) sb_max = std::max(sb_max, rs[g0 / 16 + b]);
                const float smax = fp8_e4m3_to_f32(sb_max);
                const float inv = smax > 0.0f ? (is_fp8 ? (target / smax) : (target * (1.0f / smax))) : 0.0f;
                const double gscale = static_cast<double>(smax) * (factor[e] / static_cast<double>(target));
                for (int b = 0; b < grp_blks; ++b) {
                    const float rsc = fp8_e4m3_to_f32(rs[g0 / 16 + b]) * inv;
                    for (int j = 0; j < 16; ++j) {
                        const int c = g0 + b * 16 + j;
                        const uint8_t byte = rc[c / 2];
                        const uint8_t nib = (c & 1) ? (byte >> 4) : (byte & 0xFu);
                        const double mag =
                            is_fp8 ? static_cast<double>(fp8_e4m3_to_f32(f32_to_e4m3(k_e2m1[nib & 7u] * rsc)))
                                   : static_cast<double>(std::fmaf(k_e2m1[nib & 7u], rsc, 12582912.0f) - 12582912.0f);
                        out_q[c] = ((nib & 8u) ? -mag : mag) * gscale;
                    }
                }
            }
        } else {
            for (int c = 0; c < cols; ++c) {
                const std::size_t i = row_idx * cols + c;
                const double sc = std::ldexp(1.0, static_cast<int>(scales[i / 32]) - 127);
                const double v = static_cast<double>(fp8_e4m3_to_f32(codes[i])) * sc;
                out_raw[c] = v;
                if (is_fp8) {
                    out_q[c] = v;
                } else {
                    const uint32_t b = codes[i];
                    const uint32_t exp = (b >> 3) & 0xFu;
                    const uint32_t m = ((b & 7u) | 8u) << 3;
                    const uint32_t sh = 15u - exp;
                    const int mag = static_cast<int>((m + ((1u << sh) >> 1)) >> sh);
                    const int s8 = (b & 0x80u) ? -mag : mag;
                    out_q[c] = static_cast<double>(s8) * 4.0 * sc;
                }
            }
        }
    };

    std::vector<float> got_a, got_d;
    std::vector<double> ref_a, ref_d, raw_a, raw_d, grow, urow, drow, grow_q, urow_q, drow_q;
    for (int t = 0; t < tokens; t += 17) {
        const double xs = x_sc[t];
        for (int k = 0; k < k_topk; ++k) {
            const int dst = t * k_topk + k;
            const int e = idx[dst];
            const int pp = pos_of[dst];
            for (int i = 0; i < k_i; i += 19) {
                row_exact(w13_codes, w13_scales, w13_factor, w13.fmt, 2 * k_i, k_h, e, 2 * i, grow, grow_q);
                row_exact(w13_codes, w13_scales, w13_factor, w13.fmt, 2 * k_i, k_h, e, 2 * i + 1, urow, urow_q);
                double g = 0.0, u = 0.0, gq = 0.0, uq = 0.0;
                for (int c = 0; c < k_h; ++c) {
                    const double xv = x_q_vals[static_cast<std::size_t>(t) * k_h + c] * xs;
                    g += grow[c] * xv;
                    u += urow[c] * xv;
                    gq += grow_q[c] * xv;
                    uq += urow_q[c] * xv;
                }
                raw_a.push_back(swiglu_ref(g, u));
                ref_a.push_back(swiglu_ref(gq, uq));
                got_a.push_back(act_g[static_cast<std::size_t>(pp) * k_i + i]);
            }
            const double as = act_sc[pp];
            for (int n = 0; n < k_h; n += 31) {
                row_exact(w2_codes, w2_scales, w2_factor, w2.fmt, k_h, k_i, e, n, drow, drow_q);
                double acc = 0.0, acc_q = 0.0;
                for (int c = 0; c < k_i; ++c) {
                    const double av = act_q_vals[static_cast<std::size_t>(pp) * k_i + c] * as;
                    acc += drow[c] * av;
                    acc_q += drow_q[c] * av;
                }
                raw_d.push_back(acc);
                ref_d.push_back(acc_q);
                got_d.push_back(down_g[static_cast<std::size_t>(dst) * k_h + n]);
            }
        }
    }

    const double rms_a = rms(ref_a);
    const double rms_d = rms(ref_d);
    const char* tag = is_fp8 ? "fp8" : "int8";
    char what[96];
    std::snprintf(what, sizeof(what), "wgemm_gate_up_%s %.*s T=%d", tag,
                  static_cast<int>(weights::name_of(w13.fmt).size()),
                  weights::name_of(w13.fmt).data(), tokens);
    ok &= OracleCheck{what, 1.0 / 64.0, 2e-3 + 2e-3 * rms_a, 1.0}(got_a, ref_a);
    std::snprintf(what, sizeof(what), "wgemm_down_%s %.*s T=%d", tag,
                  static_cast<int>(weights::name_of(w2.fmt).size()),
                  weights::name_of(w2.fmt).data(), tokens);
    ok &= OracleCheck{what, 1.0 / 64.0, 1e-3 + 2e-3 * rms_d, 1.0}(got_d, ref_d);
    const double l2_a = rel_l2(got_a, raw_a);
    const double l2_d = rel_l2(got_d, raw_d);
    const double l2_bar =
        is_fp8 ? (w13.fmt == weights::ExpertFormat::nvfp4 ? 0.03 : 0.005) : 0.015;
    if (l2_a > l2_bar || l2_d > l2_bar) ok = false;
    std::printf("  %s rel_l2 (%.*s T=%d): up=%.5f down=%.5f\n", is_fp8 ? "FP8" : "INT8",
                static_cast<int>(weights::name_of(w13.fmt).size()),
                weights::name_of(w13.fmt).data(), tokens, l2_a, l2_d);
    return ok;
}

bool test_prefill_moe_q8(const GpuContext& ctx, Rng& rng, const ExpertMatrix& w13,
                         const ExpertMatrix& w2, weights::GateUpLayout layout, int tokens) {
    constexpr moe::Shape k_sh = nn::moe_shape(ModelConfig::qwen4_35b_a3b());
    const moe::LaunchPolicy pol = nn::moe_policy(ctx.facts);
    const bool q8_up = moe::wgemm_q8_supported(w13.fmt, layout, true, pol, k_sh);
    const bool q8_dn =
        moe::wgemm_q8_supported(w2.fmt, weights::GateUpLayout::interleaved, false, pol, k_sh);
    const bool split = (layout == weights::GateUpLayout::split);
    const weights::Expert ex = make_expert_desc(w13, w2, layout);
    std::vector<float> logits(static_cast<std::size_t>(tokens) * k_sh.experts);
    for (float& v : logits) v = static_cast<float>(rng.normal() * 2.0);
    for (int t = 0; t < tokens; ++t) {
        for (int e = k_e_alloc; e < k_sh.experts; ++e) {
            logits[static_cast<std::size_t>(t) * k_sh.experts + e] = -1e30f;
        }
    }
    const std::vector<float> x = randn_bf16(rng, static_cast<std::size_t>(tokens) * k_sh.hidden, 1.0);

    DeviceArray<float> d_logits(logits), d_wts(static_cast<std::size_t>(tokens) * k_sh.top_k);
    DeviceArray<int32_t> d_idx(static_cast<std::size_t>(tokens) * k_sh.top_k),
        d_counts(k_sh.experts);
    DeviceArray<uint16_t> d_x(to_bf16(x)),
        d_act(static_cast<std::size_t>(tokens) * k_sh.top_k * k_sh.inter),
        d_down(static_cast<std::size_t>(tokens) * k_sh.top_k * k_sh.hidden);
    DeviceArray<int8_t> d_x_i8(static_cast<std::size_t>(tokens) * k_sh.hidden),
        d_act_i8(static_cast<std::size_t>(tokens) * k_sh.top_k * k_sh.inter);
    DeviceArray<float> d_x_ds(static_cast<std::size_t>(tokens) * (k_sh.hidden / 32) * 2),
        d_act_ds(static_cast<std::size_t>(tokens) * k_sh.top_k * (k_sh.inter / 32) * 2);

    const moe::WorkspaceBytes wb = moe::workspace_bytes(nn::moe_policy(ctx.facts, ctx.paths), 8, tokens, k_sh);
    DeviceArray<uint8_t> scratch(wb.scratch_bytes);
    DeviceArray<uint32_t> counters(std::max<std::size_t>(wb.counter_bytes / sizeof(uint32_t), 64));
    moe::Workspace ws{scratch.get(), scratch.bytes(), counters.get(), counters.bytes()};
    const moe::RouteWork work = moe::bind_route_work(ws, tokens, k_sh);

    moe::topk(d_logits.get(), nullptr, tokens, d_idx.get(), d_wts.get(), d_counts.get(),
              ctx.stream.get(), k_sh, true);
    moe::route(d_idx.get(), tokens, work, ctx.stream.get());
    if (q8_up) {
        moe::quantize_q8(d_x.get(), tokens, k_sh.hidden, d_x_i8.get(), d_x_ds.get(),
                         ctx.stream.get());
        moe::wgemm_gate_up_q8(ex, d_x_i8.get(), d_x_ds.get(), tokens, work, d_act.get(), pol,
                              ctx.stream.get());
    } else {
        moe::wgemm_gate_up(ex, d_x.get(), tokens, work, d_act.get(), pol, ctx.stream.get());
    }
    if (q8_dn) {
        moe::quantize_q8(d_act.get(), tokens * k_sh.top_k, k_sh.inter, d_act_i8.get(),
                         d_act_ds.get(), ctx.stream.get());
        moe::wgemm_down_q8(ex, d_act_i8.get(), d_act_ds.get(), tokens, work, d_down.get(), pol,
                           ctx.stream.get());
    } else {
        moe::wgemm_down(ex, d_act.get(), tokens, work, d_down.get(), pol, ctx.stream.get());
    }
    ctx.sync();

    const auto idx = d_idx.download();
    const auto act_g = bf16_download(d_act);
    const auto down_g = bf16_download(d_down);

    std::vector<int32_t> pdst(static_cast<std::size_t>(tokens) * k_sh.top_k);
    CUDA_CHECK(cudaMemcpy(pdst.data(), work.pair_dst, pdst.size() * sizeof(int32_t),
                          cudaMemcpyDeviceToHost));
    std::vector<int> pos_of(static_cast<std::size_t>(tokens) * k_sh.top_k);
    for (int pp = 0; pp < tokens * k_sh.top_k; ++pp) pos_of[pdst[pp]] = pp;

    std::vector<double> act_ref, dn_ref;
    std::vector<float> act_got, dn_got;
    for (int t = 0; t < tokens; t += std::max(1, tokens / 16)) {
        for (int k = 0; k < k_sh.top_k; ++k) {
            const int dst = t * k_sh.top_k + k;
            const int pp = pos_of[dst];
            const int e = idx[dst];
            std::vector<double> act_row(static_cast<std::size_t>(k_sh.inter));
            for (int i = 0; i < k_sh.inter; ++i) {
                const int gr = split ? i : (2 * i);
                const int ur = split ? (k_sh.inter + i) : (2 * i + 1);
                const float* grow =
                    &w13.decoded[(static_cast<std::size_t>(e) * 2 * k_sh.inter + gr) * k_sh.hidden];
                const float* urow =
                    &w13.decoded[(static_cast<std::size_t>(e) * 2 * k_sh.inter + ur) * k_sh.hidden];
                double g = 0.0;
                double u = 0.0;
                for (int h = 0; h < k_sh.hidden; ++h) {
                    const double xv = x[static_cast<std::size_t>(t) * k_sh.hidden + h];
                    g += static_cast<double>(grow[h]) * xv;
                    u += static_cast<double>(urow[h]) * xv;
                }
                const double a = (g / (1.0 + std::exp(-g))) * u;
                act_row[static_cast<std::size_t>(i)] = a;
                act_ref.push_back(a);
                act_got.push_back(act_g[static_cast<std::size_t>(pp) * k_sh.inter + i]);
            }
            for (int c = 0; c < k_sh.hidden; c += 16) {
                const float* drow =
                    &w2.decoded[(static_cast<std::size_t>(e) * k_sh.hidden + c) * k_sh.inter];
                double y = 0.0;
                for (int i = 0; i < k_sh.inter; ++i) {
                    y += static_cast<double>(drow[i]) * act_row[static_cast<std::size_t>(i)];
                }
                dn_ref.push_back(y);
                dn_got.push_back(down_g[static_cast<std::size_t>(dst) * k_sh.hidden + c]);
            }
        }
    }

    const double l2_a = rel_l2(act_got, act_ref);
    const double l2_d = rel_l2(dn_got, dn_ref);
    const bool ok = std::isfinite(l2_a) && std::isfinite(l2_d) && l2_a < 0.015 && l2_d < 0.015;
    std::printf("%s Q8 prefill (%.*s/%s -> %.*s T=%d): rel_l2 up=%.5f down=%.5f\n",
                ok ? "PASS" : "FAIL", static_cast<int>(weights::name_of(w13.fmt).size()),
                weights::name_of(w13.fmt).data(), split ? "split" : "interleaved",
                static_cast<int>(weights::name_of(w2.fmt).size()), weights::name_of(w2.fmt).data(),
                tokens, l2_a, l2_d);
    return ok;
}

std::vector<double> moe_up_ref(const std::vector<float>& x, const std::vector<int32_t>& idx,
                               const ExpertMatrix& w13, bool split, int m, const moe::Shape& sh,
                               bool round_act, bool exact_weight = false) {
    std::vector<double> out(static_cast<std::size_t>(m) * sh.top_k * sh.inter);
    const auto& w13_ref =
        (exact_weight && !w13.decoded_exact.empty()) ? w13.decoded_exact : w13.decoded;
    for (int mi = 0; mi < m; ++mi) {
        for (int k = 0; k < sh.top_k; ++k) {
            const int e = idx[static_cast<std::size_t>(mi) * sh.top_k + k];
            for (int i = 0; i < sh.inter; ++i) {
                const int gr = split ? i : (2 * i);
                const int ur = split ? (sh.inter + i) : (2 * i + 1);
                const float* grow =
                    &w13_ref[(static_cast<std::size_t>(e) * 2 * sh.inter + gr) * sh.hidden];
                const float* urow =
                    &w13_ref[(static_cast<std::size_t>(e) * 2 * sh.inter + ur) * sh.hidden];
                double g = 0.0, u = 0.0;
                for (int h = 0; h < sh.hidden; ++h) {
                    const double xv = x[static_cast<std::size_t>(mi) * sh.hidden + h];
                    g += static_cast<double>(grow[h]) * xv;
                    u += static_cast<double>(urow[h]) * xv;
                }
                const double gr_bf = rbf(g);
                const double ur_bf = rbf(u);
                const double act = sh.softcap_act ? swiglu_vals(gr_bf, ur_bf)
                                                  : ((gr_bf / (1.0 + std::exp(-gr_bf))) * ur_bf);
                out[(static_cast<std::size_t>(mi) * sh.top_k + k) * sh.inter + i] =
                    round_act ? rbf(act) : act;
            }
        }
    }
    return out;
}

template <typename ActT>
std::vector<double> moe_down_ref(const std::vector<ActT>& act, const std::vector<int32_t>& idx,
                                 const std::vector<float>& wts, const ExpertMatrix& w2, int m,
                                 const moe::Shape& sh, bool exact_weight = false) {
    std::vector<double> out(static_cast<std::size_t>(m) * sh.hidden);
    const auto& w2_ref =
        (exact_weight && !w2.decoded_exact.empty()) ? w2.decoded_exact : w2.decoded;
    for (int mi = 0; mi < m; ++mi) {
        for (int c = 0; c < sh.hidden; ++c) {
            double sum = 0.0;
            for (int k = 0; k < sh.top_k; ++k) {
                const int e = idx[static_cast<std::size_t>(mi) * sh.top_k + k];
                const float* row =
                    &w2_ref[(static_cast<std::size_t>(e) * sh.hidden + c) * sh.inter];
                double y = 0.0;
                for (int i = 0; i < sh.inter; ++i) {
                    y += static_cast<double>(row[i]) *
                         static_cast<double>(
                             act[(static_cast<std::size_t>(mi) * sh.top_k + k) * sh.inter + i]);
                }
                sum += static_cast<double>(wts[static_cast<std::size_t>(mi) * sh.top_k + k]) *
                       rbf(y);
            }
            out[static_cast<std::size_t>(mi) * sh.hidden + c] = rbf(sum);
        }
    }
    return out;
}

bool test_qwen4_decode_up_down(const GpuContext& ctx, Rng& rng, const ExpertMatrix& w13,
                               const ExpertMatrix& w2, weights::GateUpLayout layout, int m) {
    constexpr moe::Shape k_sh = nn::moe_shape(ModelConfig::qwen4_35b_a3b());
    const weights::Expert ex = make_expert_desc(w13, w2, layout);
    const std::vector<float> x = randn_bf16(rng, static_cast<std::size_t>(m) * k_sh.hidden, 1.0);
    const std::vector<int32_t> idx = make_routing(rng, m);
    DeviceArray<uint16_t> dx(to_bf16(x)),
        dact(static_cast<std::size_t>(m) * k_sh.top_k * k_sh.inter);
    DeviceArray<int32_t> didx(idx);

    moe::up(dx.get(), m, didx.get(), ex, dact.get(), nn::moe_policy(ctx.facts, ctx.paths), ctx.stream.get(), k_sh);
    ctx.sync();

    const bool split = (layout == weights::GateUpLayout::split);
    const auto got_act = bf16_download(dact);
    const std::vector<double> ref_act = moe_up_ref(x, idx, w13, split, m, k_sh, false);


    const double l2_up = rel_l2(got_act, ref_act);
    bool ok = std::isfinite(l2_up) && l2_up < 0.015;
    std::printf("%s qwen4 moe::up %.*s/%s M=%d: rel_l2=%.5f (bar=0.015)\n",
                ok ? "PASS" : "FAIL", static_cast<int>(weights::name_of(w13.fmt).size()),
                weights::name_of(w13.fmt).data(), split ? "split" : "interleaved", m, l2_up);

    const std::vector<float> act2 =
        randn_bf16(rng, static_cast<std::size_t>(m) * k_sh.top_k * k_sh.inter, 0.5);
    std::vector<float> wts(static_cast<std::size_t>(m) * k_sh.top_k);
    for (float& v : wts) v = static_cast<float>(rng.uniform(0.2, 2.0));
    DeviceArray<uint16_t> dact2(to_bf16(act2));
    DeviceArray<float> dwts(wts), dout(static_cast<std::size_t>(m) * k_sh.hidden);

    const auto wb = moe::workspace_bytes(nn::moe_policy(ctx.facts, ctx.paths), m, 0, k_sh);
    DeviceArray<uint8_t> dscr(std::max<std::size_t>(wb.scratch_bytes, 256));
    DeviceArray<uint32_t> dcnt(std::max<std::size_t>(wb.counter_bytes / sizeof(uint32_t), 128));
    moe::Workspace mws{dscr.get(), dscr.bytes(), dcnt.get(), dcnt.bytes()};
    moe::down(dact2.get(), m, didx.get(), dwts.get(), ex, nullptr, nullptr, dout.get(), nullptr,
              mws, nn::moe_policy(ctx.facts, ctx.paths), ctx.stream.get(), k_sh);
    ctx.sync();

    const auto got_out = dout.download();
    const std::vector<double> ref_out = moe_down_ref(act2, idx, wts, w2, m, k_sh);

    const double l2_dn = rel_l2(got_out, ref_out);
    bool ok_dn = std::isfinite(l2_dn) && l2_dn < 0.015;
    std::printf("%s qwen4 moe::down %.*s M=%d: rel_l2=%.5f (bar=0.015)\n",
                ok_dn ? "PASS" : "FAIL", static_cast<int>(weights::name_of(w2.fmt).size()),
                weights::name_of(w2.fmt).data(), m, l2_dn);
    if (m == 1) {
        moe::LaunchPolicy pol188 = nn::moe_policy(ctx.facts, ctx.paths);
        pol188.sms = 188;
        dout.poison_nan(ctx.stream.get());
        moe::down(dact2.get(), 1, didx.get(), dwts.get(), ex, nullptr, nullptr, dout.get(), nullptr,
                  mws, pol188, ctx.stream.get(), k_sh);
        ctx.sync();
        const double l2_188 = rel_l2(dout.download(), ref_out);
        const bool ok_188 = std::isfinite(l2_188) && l2_188 < 0.015;
        std::printf("%s qwen4 moe::down %.*s M=1 (sms=188): rel_l2=%.5f (bar=0.015)\n",
                    ok_188 ? "PASS" : "FAIL", static_cast<int>(weights::name_of(w2.fmt).size()),
                    weights::name_of(w2.fmt).data(), l2_188);
        ok_dn &= ok_188;
    }
    if (m == 8) {
        const std::vector<uint8_t> tree_mask = {0x01, 0x03, 0x05, 0x0B, 0x13, 0x25, 0x4B, 0x81};
        const std::vector<float> conv_w = randn(rng, static_cast<std::size_t>(k_sh.hidden) * 4, 0.2);
        const std::vector<float> conv_st = randn(rng, static_cast<std::size_t>(k_sh.hidden) * 3, 0.2);
        DeviceArray<uint8_t> dmask(tree_mask);
        DeviceArray<float> dconv_w(conv_w), dconv_st(conv_st),
            dconv_h82(static_cast<std::size_t>(m) * k_sh.hidden),
            dconv_h188(static_cast<std::size_t>(m) * k_sh.hidden),
            dout82(static_cast<std::size_t>(m) * k_sh.hidden),
            dout188(static_cast<std::size_t>(m) * k_sh.hidden),
            dout188_b(static_cast<std::size_t>(m) * k_sh.hidden);
        moe::LaunchPolicy pol82 = nn::moe_policy(ctx.facts, ctx.paths);
        pol82.sms = 82;
        moe::LaunchPolicy pol188 = pol82;
        pol188.sms = 188;
        const auto wb188 = moe::workspace_bytes(pol188, m, 0, k_sh);
        DeviceArray<uint8_t> dscr188(std::max<std::size_t>(wb188.scratch_bytes, 256));
        DeviceArray<uint32_t> dcnt188(
            std::max<std::size_t>(wb188.counter_bytes / sizeof(uint32_t), 128));
        moe::Workspace mws188{dscr188.get(), dscr188.bytes(), dcnt188.get(), dcnt188.bytes()};
        dscr.poison(0xFF, ctx.stream.get());
        dout82.poison_nan(ctx.stream.get());
        dconv_h82.poison_nan(ctx.stream.get());
        moe::down_tree(dact2.get(), m, didx.get(), dwts.get(), ex, dconv_w.get(), dconv_st.get(),
                       dout82.get(), dconv_h82.get(), dmask.get(), mws, pol82, ctx.stream.get(),
                       k_sh);
        dscr188.poison(0xFF, ctx.stream.get());
        dout188.poison_nan(ctx.stream.get());
        dconv_h188.poison_nan(ctx.stream.get());
        moe::down_tree(dact2.get(), m, didx.get(), dwts.get(), ex, dconv_w.get(), dconv_st.get(),
                       dout188.get(), dconv_h188.get(), dmask.get(), mws188, pol188,
                       ctx.stream.get(), k_sh);
        dscr188.poison(0xFF, ctx.stream.get());
        dout188_b.poison_nan(ctx.stream.get());
        moe::down_tree(dact2.get(), m, didx.get(), dwts.get(), ex, dconv_w.get(), dconv_st.get(),
                       dout188_b.get(), dconv_h188.get(), dmask.get(), mws188, pol188,
                       ctx.stream.get(), k_sh);
        ctx.sync();
        const auto h_o82 = dout82.download();
        const auto h_o188 = dout188.download();
        const auto h_o188_b = dout188_b.download();
        const auto h_c188 = dconv_h188.download();
        std::vector<double> o82_d(h_o82.begin(), h_o82.end());
        const double l2_cross = rel_l2(h_o188, o82_d);
        const bool rep_bit_eq =
            std::memcmp(h_o188.data(), h_o188_b.data(), h_o188.size() * sizeof(float)) == 0;
        const double l2_hist = rel_l2(h_c188, ref_out);
        const bool ok_tree = rep_bit_eq && std::isfinite(l2_cross) && l2_cross < 1e-4 &&
                             std::isfinite(l2_hist) && l2_hist < 0.015;
        std::printf("%s qwen4 moe::down_tree %.*s M=8 (sms82 vs sms188): rep_eq=%d cross_l2=%.6f hist_rel_l2=%.5f\n",
                    ok_tree ? "PASS" : "FAIL", static_cast<int>(weights::name_of(w2.fmt).size()),
                    weights::name_of(w2.fmt).data(), rep_bit_eq ? 1 : 0, l2_cross, l2_hist);
        ok_dn &= ok_tree;
    }
    if (m > 1 && (w2.fmt == weights::ExpertFormat::q5_k || w2.fmt == weights::ExpertFormat::q6_k)) {
        moe::Workspace empty_ws{};
        moe::down(dact2.get(), m, didx.get(), dwts.get(), ex, nullptr, nullptr, dout.get(), nullptr,
                  empty_ws, nn::moe_policy(ctx.facts, ctx.paths), ctx.stream.get(), k_sh);
        ctx.sync();
        const double l2_noscr = rel_l2(dout.download(), ref_out);
        const bool ok_ns = std::isfinite(l2_noscr) && l2_noscr < 0.015;
        std::printf("%s qwen4 moe::down %.*s M=%d (noscr): rel_l2=%.5f (bar=0.015)\n",
                    ok_ns ? "PASS" : "FAIL", static_cast<int>(weights::name_of(w2.fmt).size()),
                    weights::name_of(w2.fmt).data(), m, l2_noscr);
        ok_dn &= ok_ns;
    }
    return ok && ok_dn;
}

bool test_qwen4_cached_kquant(const GpuContext& ctx, Rng& rng, const ExpertMatrix& w13,
                              const ExpertMatrix& w2, weights::GateUpLayout layout) {
    constexpr moe::Shape k_sh = nn::moe_shape(ModelConfig::qwen4_35b_a3b());
    const std::size_t w13_stride = w13.codes->bytes() / k_e_alloc;
    const std::size_t w2_stride = w2.codes->bytes() / k_e_alloc;
    const bool split = (layout == weights::GateUpLayout::split);
    bool ok = true;
    for (int m : {1, 8}) {
        const int slots = (m == 1) ? 8 : k_e_alloc;
        DeviceArray<uint8_t> d_w13_cache(w13_stride * slots);
        DeviceArray<uint8_t> d_w2_cache(w2_stride * slots);
        DeviceArray<uint8_t> d_table(moe::cache::bytes(k_e_alloc, slots));

        moe::cache::Table tab = moe::cache::bind(d_table.get(), k_e_alloc, slots);
        tab.planes[0] = {reinterpret_cast<const std::byte*>(w13.codes->get()),
                         reinterpret_cast<std::byte*>(d_w13_cache.get()), w13_stride};
        tab.planes[1] = {reinterpret_cast<const std::byte*>(w2.codes->get()),
                         reinterpret_cast<std::byte*>(d_w2_cache.get()), w2_stride};
        tab.plane_count = 2;
        moe::cache::seed(tab, ctx.stream.get());

        weights::Expert cached_ex{};
        cached_ex.w13 = d_w13_cache.get();
        cached_ex.w2 = d_w2_cache.get();
        cached_ex.w13_format = w13.fmt;
        cached_ex.w2_format = w2.fmt;
        cached_ex.gate_up = layout;
        std::vector<int32_t> idx(static_cast<std::size_t>(m) * k_sh.top_k);
        for (int mi = 0; mi < m; ++mi) {
            for (int k = 0; k < k_sh.top_k; ++k) {
                idx[static_cast<std::size_t>(mi) * k_sh.top_k + k] = (k + 2) % k_e_alloc;
            }
        }
        const std::vector<float> x = randn_bf16(rng, static_cast<std::size_t>(m) * k_sh.hidden, 1.0);
        std::vector<float> wts(static_cast<std::size_t>(m) * k_sh.top_k);
        for (float& v : wts) v = static_cast<float>(rng.uniform(0.2, 2.0));

        DeviceArray<uint16_t> dx(to_bf16(x)),
            dact(static_cast<std::size_t>(m) * k_sh.top_k * k_sh.inter);
        DeviceArray<int32_t> didx(idx), dslot(idx.size());
        DeviceArray<float> dwts(wts), dout(static_cast<std::size_t>(m) * k_sh.hidden);

        const auto wb = moe::workspace_bytes(nn::moe_policy(ctx.facts, ctx.paths), m, 0, k_sh);
        DeviceArray<uint8_t> dscr(std::max<std::size_t>(wb.scratch_bytes, 256));
        DeviceArray<uint32_t> dcnt(std::max<std::size_t>(wb.counter_bytes / sizeof(uint32_t), 64));
        moe::Workspace mws{dscr.get(), dscr.bytes(), dcnt.get(), dcnt.bytes()};

        moe::cache::remap(tab, didx.get(), static_cast<int>(idx.size()), dslot.get(),
                          ctx.stream.get());
        moe::cache::fill(tab, ctx.facts.sms, ctx.stream.get());
        moe::up(dx.get(), m, dslot.get(), cached_ex, dact.get(),
                nn::moe_policy(ctx.facts, ctx.paths), ctx.stream.get(), k_sh);
        moe::down(dact.get(), m, dslot.get(), dwts.get(), cached_ex, nullptr, nullptr, dout.get(),
                  nullptr, mws, nn::moe_policy(ctx.facts, ctx.paths), ctx.stream.get(), k_sh);
        ctx.sync();

        const auto got_out = dout.download();
        const std::vector<double> ref_act = moe_up_ref(x, idx, w13, split, m, k_sh, true);
        const std::vector<double> ref_out = moe_down_ref(ref_act, idx, wts, w2, m, k_sh);
        const double l2 = rel_l2(got_out, ref_out);
        const bool pass = std::isfinite(l2) && l2 < 0.02;
        std::printf("%s qwen4 cached %.*s/%.*s M=%d: rel_l2=%.5f (bar=0.02)\n",
                    pass ? "PASS" : "FAIL", static_cast<int>(weights::name_of(w13.fmt).size()),
                    weights::name_of(w13.fmt).data(),
                    static_cast<int>(weights::name_of(w2.fmt).size()),
                    weights::name_of(w2.fmt).data(), m, l2);
        ok &= pass;
    }
    return ok;
}

bool test_fp8_block_suite(const GpuContext& ctx, Rng& rng) {
    constexpr moe::Shape k_q4 = nn::moe_shape(ModelConfig::qwen4_35b_a3b());
    bool ok = true;

    const ExpertMatrix w13 =
        make_expert_matrix(rng, 2 * k_q4.inter, k_q4.hidden, weights::ExpertFormat::fp8_block, 0.01);
    const ExpertMatrix w2 =
        make_expert_matrix(rng, k_q4.hidden, k_q4.inter, weights::ExpertFormat::fp8_block, 0.01);
    ok &= test_dequant(ctx, w13);
    ok &= test_dequant(ctx, w2);

    {
        constexpr int k_r = 256;
        constexpr int k_c = 256;
        std::vector<uint8_t> codes(static_cast<std::size_t>(k_r) * k_c);
        for (std::size_t i = 0; i < codes.size(); ++i) {
            const uint32_t idx = static_cast<uint32_t>(i % 254u);
            codes[i] = static_cast<uint8_t>(idx < 127u ? idx : (idx + 1u));
        }
        for (int r = 0; r < 128; ++r) {
            for (int c = 0; c < 128; ++c) {
                codes[static_cast<std::size_t>(r) * k_c + c] =
                    static_cast<uint8_t>(1u + ((r + c) % 7));
            }
        }
        const std::vector<float> scales{64.0f, 0.0f, -10.0f, 0.005126953125f};
        DeviceArray<uint8_t> d_codes(codes);
        DeviceArray<float> d_scales(scales);
        DeviceArray<int32_t> d_exp(std::vector<int32_t>{0});
        DeviceArray<uint16_t> d_out(static_cast<std::size_t>(k_r) * k_c);
        CUDA_CHECK(cudaMemsetAsync(d_out.get(), 0xFF, d_out.bytes(), ctx.stream.get()));
        moe::dequant_experts(d_codes.get(), d_scales.get(), nullptr, d_exp.get(), 1, k_r, k_c,
                             weights::ExpertFormat::fp8_block, d_out.get(), ctx.stream.get());
        ctx.sync();
        const auto got = bf16_download(d_out);
        std::size_t bad = 0;
        for (int r = 0; r < k_r; ++r) {
            for (int c = 0; c < k_c; ++c) {
                const float sc = scales[static_cast<std::size_t>((r / 128) * 2 + (c / 128))];
                const float want = round_bf16_f32(
                    fp8_e4m3_to_f32(codes[static_cast<std::size_t>(r) * k_c + c]) * sc);
                if (got[static_cast<std::size_t>(r) * k_c + c] != want) ++bad;
            }
        }
        std::printf("%s dequant_experts fp8_block all-254+subnormal+zero: %zu mismatches\n",
                    bad == 0 ? "PASS" : "FAIL", bad);
        ok &= (bad == 0);
    }

    const weights::Expert ex = make_expert_desc(w13, w2, weights::GateUpLayout::split);
    for (int sms : {82, 128, 188}) {
        for (int m : {1, 2, 4, 8}) {
            gpu::Facts facts = ctx.facts;
            facts.sms = sms;
            const moe::LaunchPolicy pol = nn::moe_policy(facts, ctx.paths);
            const std::vector<float> x =
                randn_bf16(rng, static_cast<std::size_t>(m) * k_q4.hidden, 0.5);
            const std::vector<int32_t> idx = make_routing(rng, m, k_q4.top_k, k_e_alloc);
            DeviceArray<uint16_t> dx(to_bf16(x)),
                dact(static_cast<std::size_t>(m) * k_q4.top_k * k_q4.inter);
            DeviceArray<int32_t> didx(idx);
            CUDA_CHECK(cudaMemsetAsync(dact.get(), 0xFF, dact.bytes(), ctx.stream.get()));
            moe::up(dx.get(), m, didx.get(), ex, dact.get(), pol, ctx.stream.get(), k_q4);
            ctx.sync();

            const auto got_act = bf16_download(dact);
            const std::vector<double> ref_act = moe_up_ref(x, idx, w13, true, m, k_q4, false, true);
            const double l2_up = rel_l2(got_act, ref_act);
            char what[96];
            std::snprintf(what, sizeof(what), "fp8_block up M=%d sms=%d", m, sms);
            ok &= OracleCheck{what, 1.0 / 64.0, 2e-3 + 2e-3 * rms(ref_act), 0.02}(got_act, ref_act);
            ok &= (std::isfinite(l2_up) && l2_up <= 0.004);

            const std::vector<float> act2 =
                randn_bf16(rng, static_cast<std::size_t>(m) * k_q4.top_k * k_q4.inter, 0.5);
            std::vector<float> wts(static_cast<std::size_t>(m) * k_q4.top_k);
            for (float& v : wts) v = static_cast<float>(rng.uniform(0.2, 2.0));
            DeviceArray<uint16_t> dact2(to_bf16(act2));
            DeviceArray<float> dwts(wts), dout(static_cast<std::size_t>(m) * k_q4.hidden);
            const auto wb = moe::workspace_bytes(pol, m, 0, k_q4);
            DeviceArray<uint8_t> dscr(std::max<std::size_t>(wb.scratch_bytes, 256));
            DeviceArray<uint32_t> dcnt(std::max<std::size_t>(wb.counter_bytes / sizeof(uint32_t), 64));
            CUDA_CHECK(cudaMemsetAsync(dout.get(), 0xFF, dout.bytes(), ctx.stream.get()));
            CUDA_CHECK(cudaMemsetAsync(dscr.get(), 0xFF, dscr.bytes(), ctx.stream.get()));
            CUDA_CHECK(cudaMemsetAsync(dcnt.get(), 0, dcnt.bytes(), ctx.stream.get()));
            moe::Workspace mws{dscr.get(), dscr.bytes(), dcnt.get(), dcnt.bytes()};
            moe::down(dact2.get(), m, didx.get(), dwts.get(), ex, nullptr, nullptr, dout.get(),
                      nullptr, mws, pol, ctx.stream.get(), k_q4);
            ctx.sync();

            const auto got_out = dout.download();
            const std::vector<double> ref_out = moe_down_ref(act2, idx, wts, w2, m, k_q4, true);
            const double l2_dn = rel_l2(got_out, ref_out);
            std::snprintf(what, sizeof(what), "fp8_block down M=%d sms=%d", m, sms);
            ok &= OracleCheck{what, 1.0 / 64.0, 1e-4 + 2e-3 * rms(ref_out), 0.02}(got_out, ref_out);
            ok &= (std::isfinite(l2_dn) && l2_dn <= 0.004);

            if (sms == 188 && (m == 4 || m == 8)) {
                const std::vector<uint8_t> tmask(static_cast<std::size_t>(m), 0x01u);
                DeviceArray<uint8_t> dtmask(tmask);
                DeviceArray<float> dout_tree(static_cast<std::size_t>(m) * k_q4.hidden);
                CUDA_CHECK(cudaMemsetAsync(dout_tree.get(), 0xFF, dout_tree.bytes(), ctx.stream.get()));
                moe::down_tree(dact2.get(), m, didx.get(), dwts.get(), ex, nullptr, nullptr,
                               dout_tree.get(), nullptr, dtmask.get(), mws, pol, ctx.stream.get(),
                               k_q4);
                ctx.sync();
                const auto got_tree = dout_tree.download();
                ok &= (std::memcmp(got_tree.data(), got_out.data(),
                                   got_out.size() * sizeof(float)) == 0);
            }
            if (sms == 188 && m == 4) {
                DeviceArray<uint16_t> dact_g(dact.count());
                DeviceArray<float> dout_g(dout.count());
                CUDA_CHECK(cudaMemsetAsync(dact_g.get(), 0xFF, dact_g.bytes(), ctx.stream.get()));
                CUDA_CHECK(cudaMemsetAsync(dout_g.get(), 0xFF, dout_g.bytes(), ctx.stream.get()));
                cudaGraph_t gr = nullptr;
                cudaGraphExec_t ge = nullptr;
                CUDA_CHECK(cudaStreamBeginCapture(ctx.stream.get(),
                                                  cudaStreamCaptureModeThreadLocal));
                moe::up(dx.get(), m, didx.get(), ex, dact_g.get(), pol, ctx.stream.get(), k_q4);
                moe::down(dact2.get(), m, didx.get(), dwts.get(), ex, nullptr, nullptr,
                          dout_g.get(), nullptr, mws, pol, ctx.stream.get(), k_q4);
                CUDA_CHECK(cudaStreamEndCapture(ctx.stream.get(), &gr));
                CUDA_CHECK(cudaGraphInstantiate(&ge, gr, nullptr, nullptr, 0));
                CUDA_CHECK(cudaGraphLaunch(ge, ctx.stream.get()));
                ctx.sync();
                CUDA_CHECK(cudaGraphExecDestroy(ge));
                CUDA_CHECK(cudaGraphDestroy(gr));
                const auto g_act = dact_g.download();
                const auto e_act = dact.download();
                const auto g_out = dout_g.download();
                ok &= (g_act == e_act && g_out == got_out);
            }
        }
    }

    {
        std::vector<uint8_t> sub_w13(
            static_cast<std::size_t>(k_e_alloc) * 2 * k_q4.inter * k_q4.hidden);
        for (std::size_t i = 0; i < sub_w13.size(); ++i) {
            const uint8_t mag = static_cast<uint8_t>(1u + (i % 7u));
            sub_w13[i] = ((i & 8u) != 0u) ? static_cast<uint8_t>(0x80u | mag) : mag;
        }
        std::vector<float> sub_sc(
            static_cast<std::size_t>(k_e_alloc) * (2 * k_q4.inter / 128) * (k_q4.hidden / 128),
            64.0f);
        ExpertMatrix sub_m{};
        sub_m.rows = 2 * k_q4.inter;
        sub_m.cols = k_q4.hidden;
        sub_m.fmt = weights::ExpertFormat::fp8_block;
        sub_m.decoded.resize(sub_w13.size());
        for (std::size_t i = 0; i < sub_w13.size(); ++i) {
            sub_m.decoded[i] = round_bf16_f32(fp8_e4m3_to_f32(sub_w13[i]) * 64.0f);
        }
        sub_m.codes.emplace(sub_w13);
        sub_m.row_scales.emplace(sub_sc);
        const weights::Expert sub_ex = make_expert_desc(sub_m, w2, weights::GateUpLayout::split);
        const std::vector<float> x = randn_bf16(rng, k_q4.hidden, 0.5);
        const std::vector<int32_t> idx = make_routing(rng, 1, k_q4.top_k, k_e_alloc);
        DeviceArray<uint16_t> dx(to_bf16(x)), dact(static_cast<std::size_t>(k_q4.top_k) * k_q4.inter);
        DeviceArray<int32_t> didx(idx);
        CUDA_CHECK(cudaMemsetAsync(dact.get(), 0xFF, dact.bytes(), ctx.stream.get()));
        moe::up(dx.get(), 1, didx.get(), sub_ex, dact.get(), nn::moe_policy(ctx.facts, ctx.paths),
                ctx.stream.get(), k_q4);
        ctx.sync();
        const auto got = bf16_download(dact);
        const std::vector<double> ref = moe_up_ref(x, idx, sub_m, true, 1, k_q4, false);
        double got_n2 = 0.0, ref_n2 = 0.0;
        for (std::size_t i = 0; i < got.size(); ++i) {
            got_n2 += static_cast<double>(got[i]) * got[i];
            ref_n2 += ref[i] * ref[i];
        }
        const double l2 = rel_l2(got, ref);
        const bool pass =
            (std::sqrt(got_n2) > 0.5 * std::sqrt(ref_n2)) && std::isfinite(l2) && l2 <= 0.004;
        std::printf("%s fp8_block pure-subnormal M=1: norm=%.4f/%.4f rel_l2=%.5f\n",
                    pass ? "PASS" : "FAIL", std::sqrt(got_n2), std::sqrt(ref_n2), l2);
        ok &= pass;
    }

    const moe::LaunchPolicy pol_fp8 = nn::moe_policy(ctx.facts, ctx.paths);
    if (moe::wgemm_fp8_supported(weights::ExpertFormat::fp8_block, weights::GateUpLayout::split,
                                 true, pol_fp8, k_q4)) {
        for (int tokens : {16, 48, 128, 256, 512, 1024}) {
            std::vector<float> logits(static_cast<std::size_t>(tokens) * k_q4.experts);
            for (float& v : logits) v = static_cast<float>(rng.normal() * 2.0);
            for (int t = 0; t < tokens; ++t) {
                for (int e = k_e_alloc; e < k_q4.experts; ++e) {
                    logits[static_cast<std::size_t>(t) * k_q4.experts + e] = -1e30f;
                }
            }
            const std::vector<float> x =
                randn_bf16(rng, static_cast<std::size_t>(tokens) * k_q4.hidden, 0.5);
            DeviceArray<float> d_logits(logits), d_wts(static_cast<std::size_t>(tokens) * k_q4.top_k);
            DeviceArray<int32_t> d_idx(static_cast<std::size_t>(tokens) * k_q4.top_k),
                d_counts(k_q4.experts);
            DeviceArray<uint16_t> d_x(to_bf16(x)),
                d_act(static_cast<std::size_t>(tokens) * k_q4.top_k * k_q4.inter),
                d_down(static_cast<std::size_t>(tokens) * k_q4.top_k * k_q4.hidden);
            DeviceArray<uint8_t> d_xq(static_cast<std::size_t>(tokens) * k_q4.hidden),
                d_aq(static_cast<std::size_t>(tokens) * k_q4.top_k * k_q4.inter);
            DeviceArray<float> d_xs(static_cast<std::size_t>(tokens)),
                d_as(static_cast<std::size_t>(tokens) * k_q4.top_k);
            CUDA_CHECK(cudaMemsetAsync(d_act.get(), 0xFF, d_act.bytes(), ctx.stream.get()));
            CUDA_CHECK(cudaMemsetAsync(d_down.get(), 0xFF, d_down.bytes(), ctx.stream.get()));
            const auto wb = moe::workspace_bytes(pol_fp8, 8, tokens, k_q4);
            DeviceArray<uint8_t> dscr(wb.scratch_bytes);
            DeviceArray<uint32_t> dcnt(std::max<std::size_t>(wb.counter_bytes / sizeof(uint32_t), 64));
            moe::Workspace mws{dscr.get(), dscr.bytes(), dcnt.get(), dcnt.bytes()};
            const moe::RouteWork work = moe::bind_route_work(mws, tokens, k_q4);

            moe::topk(d_logits.get(), nullptr, tokens, d_idx.get(), d_wts.get(), d_counts.get(),
                      ctx.stream.get(), k_q4, true);
            moe::route(d_idx.get(), tokens, work, ctx.stream.get());
            moe::quantize_fp8(d_x.get(), tokens, k_q4.hidden, d_xq.get(), d_xs.get(),
                              ctx.stream.get());
            moe::wgemm_gate_up_fp8(ex, d_xq.get(), d_xs.get(), tokens, work, d_act.get(), pol_fp8,
                                   ctx.stream.get());
            moe::quantize_fp8(d_act.get(), tokens * k_q4.top_k, k_q4.inter, d_aq.get(), d_as.get(),
                              ctx.stream.get());
            moe::wgemm_down_fp8(ex, d_aq.get(), d_as.get(), tokens, work, d_down.get(), pol_fp8,
                                ctx.stream.get());
            ctx.sync();

            const auto idx = d_idx.download();
            const auto xq_h = d_xq.download();
            const auto xs_h = d_xs.download();
            const auto aq_h = d_aq.download();
            const auto as_h = d_as.download();
            const auto act_g = bf16_download(d_act);
            const auto dn_g = bf16_download(d_down);
            std::vector<int32_t> pdst(static_cast<std::size_t>(tokens) * k_q4.top_k);
            CUDA_CHECK(cudaMemcpy(pdst.data(), work.pair_dst, pdst.size() * sizeof(int32_t),
                                  cudaMemcpyDeviceToHost));
            std::vector<int> pos_of(pdst.size());
            for (std::size_t pp = 0; pp < pdst.size(); ++pp) pos_of[pdst[pp]] = static_cast<int>(pp);

            std::vector<float> got_a, got_d;
            std::vector<double> ref_aq, ref_dq, ref_abf, ref_dbf;
            const int step = std::max(1, tokens / 16);
            for (int t = 0; t < tokens; t += step) {
                for (int k = 0; k < k_q4.top_k; ++k) {
                    const int dst = t * k_q4.top_k + k;
                    const int pp = pos_of[dst];
                    const int e = idx[dst];
                    for (int i = 0; i < k_q4.inter; i += 17) {
                        const float* gr =
                            &w13.decoded_exact[(static_cast<std::size_t>(e) * 2 * k_q4.inter + i) *
                                               k_q4.hidden];
                        const float* ur =
                            &w13.decoded_exact[(static_cast<std::size_t>(e) * 2 * k_q4.inter +
                                                k_q4.inter + i) *
                                               k_q4.hidden];
                        double gq = 0.0, uq = 0.0, gbf = 0.0, ubf = 0.0;
                        for (int c = 0; c < k_q4.hidden; ++c) {
                            const double xvq =
                                static_cast<double>(fp8_e4m3_to_f32(
                                    xq_h[static_cast<std::size_t>(t) * k_q4.hidden + c])) *
                                xs_h[t];
                            const double xvbf = x[static_cast<std::size_t>(t) * k_q4.hidden + c];
                            gq += static_cast<double>(gr[c]) * xvq;
                            uq += static_cast<double>(ur[c]) * xvq;
                            gbf += static_cast<double>(gr[c]) * xvbf;
                            ubf += static_cast<double>(ur[c]) * xvbf;
                        }
                        auto silu_mul = [](double g, double u) {
                            const double grb = rbf(g);
                            const double urb = rbf(u);
                            return (grb / (1.0 + std::exp(-grb))) * urb;
                        };
                        ref_aq.push_back(silu_mul(gq, uq));
                        ref_abf.push_back(silu_mul(gbf, ubf));
                        got_a.push_back(act_g[static_cast<std::size_t>(pp) * k_q4.inter + i]);
                    }
                    for (int n = 0; n < k_q4.hidden; n += 29) {
                        const float* dr =
                            &w2.decoded_exact[(static_cast<std::size_t>(e) * k_q4.hidden + n) *
                                              k_q4.inter];
                        double yq = 0.0, ybf = 0.0;
                        for (int c = 0; c < k_q4.inter; ++c) {
                            const double avq =
                                static_cast<double>(fp8_e4m3_to_f32(
                                    aq_h[static_cast<std::size_t>(pp) * k_q4.inter + c])) *
                                as_h[pp];
                            const double avbf = act_g[static_cast<std::size_t>(pp) * k_q4.inter + c];
                            yq += static_cast<double>(dr[c]) * avq;
                            ybf += static_cast<double>(dr[c]) * avbf;
                        }
                        ref_dq.push_back(yq);
                        ref_dbf.push_back(ybf);
                        got_d.push_back(dn_g[static_cast<std::size_t>(dst) * k_q4.hidden + n]);
                    }
                }
            }
            const double l2_aq = rel_l2(got_a, ref_aq);
            const double l2_dq = rel_l2(got_d, ref_dq);
            const double l2_abf = rel_l2(got_a, ref_abf);
            const double l2_dbf = rel_l2(got_d, ref_dbf);
            const bool pass = std::isfinite(l2_aq) && std::isfinite(l2_dq) && l2_aq <= 0.005 &&
                              l2_dq <= 0.005 && l2_abf <= 0.05 && l2_dbf <= 0.04;
            std::printf("%s wgemm_fp8 fp8_block T=%d: q(up=%.5f dn=%.5f) bf(up=%.5f dn=%.5f)\n",
                        pass ? "PASS" : "FAIL", tokens, l2_aq, l2_dq, l2_abf, l2_dbf);
            ok &= pass;
        }
    }

    {
        gpu::Facts no_fp8 = ctx.facts;
        no_fp8.has_fp8 = false;
        const moe::LaunchPolicy pol_no_fp8 = nn::moe_policy(no_fp8, ctx.paths);
        SEPPIA_TEST_CHECK(!moe::wgemm_fp8_supported(weights::ExpertFormat::fp8_block,
                                                    weights::GateUpLayout::split, true, pol_no_fp8,
                                                    k_q4));
    }

    {
        constexpr int k_slots = k_q4.top_k;
        static_assert(k_slots < k_e_alloc);
        const std::size_t w13_stride = w13.codes->bytes() / k_e_alloc;
        const std::size_t w13_sc_stride = w13.row_scales->bytes() / k_e_alloc;
        const std::size_t w2_stride = w2.codes->bytes() / k_e_alloc;
        const std::size_t w2_sc_stride = w2.row_scales->bytes() / k_e_alloc;
        DeviceArray<uint8_t> c_w13(w13_stride * k_slots), c_w13_sc(w13_sc_stride * k_slots),
            c_w2(w2_stride * k_slots), c_w2_sc(w2_sc_stride * k_slots);
        DeviceArray<uint8_t> d_table(moe::cache::bytes(k_e_alloc, k_slots));
        moe::cache::Table tab = moe::cache::bind(d_table.get(), k_e_alloc, k_slots);
        tab.planes[0] = {reinterpret_cast<const std::byte*>(w13.codes->get()),
                         reinterpret_cast<std::byte*>(c_w13.get()), w13_stride};
        tab.planes[1] = {reinterpret_cast<const std::byte*>(w13.row_scales->get()),
                         reinterpret_cast<std::byte*>(c_w13_sc.get()), w13_sc_stride};
        tab.planes[2] = {reinterpret_cast<const std::byte*>(w2.codes->get()),
                         reinterpret_cast<std::byte*>(c_w2.get()), w2_stride};
        tab.planes[3] = {reinterpret_cast<const std::byte*>(w2.row_scales->get()),
                         reinterpret_cast<std::byte*>(c_w2_sc.get()), w2_sc_stride};
        tab.plane_count = 4;
        moe::cache::seed(tab, ctx.stream.get());

        weights::Expert cached_ex = ex;
        cached_ex.w13 = c_w13.get();
        cached_ex.w13_scale = c_w13_sc.get();
        cached_ex.w2 = c_w2.get();
        cached_ex.w2_scale = c_w2_sc.get();

        const std::vector<float> x = randn_bf16(rng, k_q4.hidden, 0.5);
        std::vector<float> wts(k_q4.top_k, 0.25f);
        DeviceArray<uint16_t> dx(to_bf16(x)), dact_r(k_q4.top_k * k_q4.inter),
            dact_c(k_q4.top_k * k_q4.inter);
        DeviceArray<float> dwts(wts), dout_r(k_q4.hidden), dout_c(k_q4.hidden);
        const moe::LaunchPolicy pol = nn::moe_policy(ctx.facts, ctx.paths);
        moe::Workspace empty_ws{};

        bool cache_ok = true;
        for (int round = 0; round < 3; ++round) {
            std::vector<int32_t> idx(k_q4.top_k);
            for (int k = 0; k < k_q4.top_k; ++k) {
                idx[k] = (round * 3 + k) % k_e_alloc;
            }
            DeviceArray<int32_t> didx(idx), dslot(k_q4.top_k);
            CUDA_CHECK(cudaMemsetAsync(dout_r.get(), 0xFF, dout_r.bytes(), ctx.stream.get()));
            CUDA_CHECK(cudaMemsetAsync(dout_c.get(), 0xFF, dout_c.bytes(), ctx.stream.get()));
            moe::up(dx.get(), 1, didx.get(), ex, dact_r.get(), pol, ctx.stream.get(), k_q4);
            moe::down(dact_r.get(), 1, didx.get(), dwts.get(), ex, nullptr, nullptr, dout_r.get(),
                      nullptr, empty_ws, pol, ctx.stream.get(), k_q4);

            moe::cache::remap(tab, didx.get(), k_q4.top_k, dslot.get(), ctx.stream.get());
            moe::cache::fill(tab, ctx.facts.sms, ctx.stream.get());
            moe::up(dx.get(), 1, dslot.get(), cached_ex, dact_c.get(), pol, ctx.stream.get(), k_q4);
            moe::down(dact_c.get(), 1, dslot.get(), dwts.get(), cached_ex, nullptr, nullptr,
                      dout_c.get(), nullptr, empty_ws, pol, ctx.stream.get(), k_q4);
            ctx.sync();
            const auto gr = dout_r.download();
            const auto gc = dout_c.download();
            cache_ok &= (std::memcmp(gr.data(), gc.data(), gr.size() * sizeof(float)) == 0);
        }
        std::printf("%s fp8_block 4-plane moe::cache parity (forced evictions)\n",
                    cache_ok ? "PASS" : "FAIL");
        ok &= cache_ok;
    }

    return ok;
}

bool test_qwen4_nvfp4_suite(const GpuContext& ctx, Rng& rng) {
    constexpr moe::Shape k_q4 = nn::moe_shape(ModelConfig::qwen4_35b_a3b());
    bool ok = true;

    const ExpertMatrix w13 =
        make_expert_matrix(rng, 2 * k_q4.inter, k_q4.hidden, weights::ExpertFormat::nvfp4, 0.03);
    const ExpertMatrix w2 =
        make_expert_matrix(rng, k_q4.hidden, k_q4.inter, weights::ExpertFormat::nvfp4, 0.03);
    ok &= test_dequant(ctx, w13);
    ok &= test_dequant(ctx, w2);

    const weights::Expert ex_inter = make_expert_desc(w13, w2, weights::GateUpLayout::interleaved);
    const weights::Expert ex_split = make_expert_desc(w13, w2, weights::GateUpLayout::split);

    for (int sms : {82, 128, 170}) {
        for (int m : {1, 2, 4, 8}) {
            gpu::Facts facts = ctx.facts;
            facts.sms = sms;
            const moe::LaunchPolicy pol = nn::moe_policy(facts, ctx.paths);
            const std::vector<float> x =
                randn_bf16(rng, static_cast<std::size_t>(m) * k_q4.hidden, 0.5);
            const std::vector<int32_t> idx = make_routing(rng, m, k_q4.top_k, k_e_alloc);
            DeviceArray<uint16_t> dx(to_bf16(x)),
                dact(static_cast<std::size_t>(m) * k_q4.top_k * k_q4.inter);
            DeviceArray<int32_t> didx(idx);
            CUDA_CHECK(cudaMemsetAsync(dact.get(), 0xFF, dact.bytes(), ctx.stream.get()));
            moe::up(dx.get(), m, didx.get(), ex_inter, dact.get(), pol, ctx.stream.get(), k_q4);
            ctx.sync();

            const auto got_act = bf16_download(dact);
            const std::vector<double> ref_act =
                moe_up_ref(x, idx, w13, false, m, k_q4, false, m == 1);
            const std::vector<double> ref_act_exact =
                (m == 1) ? ref_act : moe_up_ref(x, idx, w13, false, m, k_q4, false, true);
            const double l2_up = rel_l2(got_act, ref_act_exact);
            char what[96];
            std::snprintf(what, sizeof(what), "qwen4_nvfp4 up M=%d sms=%d", m, sms);
            ok &= OracleCheck{what, 1.0 / 64.0, 2e-3 + 2e-3 * rms(ref_act), 0.02}(got_act, ref_act);
            ok &= (std::isfinite(l2_up) && l2_up <= 0.005);

            const std::vector<float> act2 =
                randn_bf16(rng, static_cast<std::size_t>(m) * k_q4.top_k * k_q4.inter, 0.5);
            std::vector<float> wts(static_cast<std::size_t>(m) * k_q4.top_k);
            for (float& v : wts) v = static_cast<float>(rng.uniform(0.2, 2.0));
            DeviceArray<uint16_t> dact2(to_bf16(act2));
            DeviceArray<float> dwts(wts), dout(static_cast<std::size_t>(m) * k_q4.hidden);
            const auto wb = moe::workspace_bytes(pol, m, 0, k_q4);
            DeviceArray<uint8_t> dscr(std::max<std::size_t>(wb.scratch_bytes, 256));
            DeviceArray<uint32_t> dcnt(std::max<std::size_t>(wb.counter_bytes / sizeof(uint32_t), 64));
            CUDA_CHECK(cudaMemsetAsync(dout.get(), 0xFF, dout.bytes(), ctx.stream.get()));
            CUDA_CHECK(cudaMemsetAsync(dscr.get(), 0xFF, dscr.bytes(), ctx.stream.get()));
            CUDA_CHECK(cudaMemsetAsync(dcnt.get(), 0, dcnt.bytes(), ctx.stream.get()));
            moe::Workspace mws{dscr.get(), dscr.bytes(), dcnt.get(), dcnt.bytes()};
            moe::down(dact2.get(), m, didx.get(), dwts.get(), ex_inter, nullptr, nullptr,
                      dout.get(), nullptr, mws, pol, ctx.stream.get(), k_q4);
            ctx.sync();

            const auto got_out = dout.download();
            const std::vector<double> ref_out = moe_down_ref(act2, idx, wts, w2, m, k_q4, m == 1);
            const std::vector<double> ref_out_exact =
                (m == 1) ? ref_out : moe_down_ref(act2, idx, wts, w2, m, k_q4, true);
            const double l2_dn = rel_l2(got_out, ref_out_exact);
            std::snprintf(what, sizeof(what), "qwen4_nvfp4 down M=%d sms=%d", m, sms);
            ok &= OracleCheck{what, 1.0 / 64.0, 1e-4 + 2e-3 * rms(ref_out), 0.02}(got_out, ref_out);
            ok &= (std::isfinite(l2_dn) && l2_dn <= 0.005);

            if (sms == 170 && m == 4) {
                DeviceArray<uint16_t> dact_sp(dact.count());
                CUDA_CHECK(cudaMemsetAsync(dact_sp.get(), 0xFF, dact_sp.bytes(), ctx.stream.get()));
                moe::up(dx.get(), m, didx.get(), ex_split, dact_sp.get(), pol, ctx.stream.get(),
                        k_q4);
                ctx.sync();
                const auto got_sp = bf16_download(dact_sp);
                const std::vector<double> ref_sp =
                    moe_up_ref(x, idx, w13, true, m, k_q4, false, false);
                const std::vector<double> ref_sp_exact =
                    moe_up_ref(x, idx, w13, true, m, k_q4, false, true);
                const double l2_sp = rel_l2(got_sp, ref_sp_exact);
                ok &= OracleCheck{"qwen4_nvfp4 up/split M=4 sms=170", 1.0 / 64.0,
                                  2e-3 + 2e-3 * rms(ref_sp), 0.02}(got_sp, ref_sp);
                ok &= (std::isfinite(l2_sp) && l2_sp <= 0.005);

                const std::vector<uint8_t> tmask(static_cast<std::size_t>(m), 0x01u);
                DeviceArray<uint8_t> dtmask(tmask);
                DeviceArray<float> dout_tree(static_cast<std::size_t>(m) * k_q4.hidden);
                CUDA_CHECK(
                    cudaMemsetAsync(dout_tree.get(), 0xFF, dout_tree.bytes(), ctx.stream.get()));
                moe::down_tree(dact2.get(), m, didx.get(), dwts.get(), ex_inter, nullptr, nullptr,
                               dout_tree.get(), nullptr, dtmask.get(), mws, pol, ctx.stream.get(),
                               k_q4);
                ctx.sync();
                const auto got_tree = dout_tree.download();
                ok &= (std::memcmp(got_tree.data(), got_out.data(),
                                   got_out.size() * sizeof(float)) == 0);

                DeviceArray<uint16_t> dact_g(dact.count());
                DeviceArray<float> dout_g(dout.count());
                CUDA_CHECK(cudaMemsetAsync(dact_g.get(), 0xFF, dact_g.bytes(), ctx.stream.get()));
                CUDA_CHECK(cudaMemsetAsync(dout_g.get(), 0xFF, dout_g.bytes(), ctx.stream.get()));
                cudaGraph_t gr = nullptr;
                cudaGraphExec_t ge = nullptr;
                CUDA_CHECK(cudaStreamBeginCapture(ctx.stream.get(),
                                                  cudaStreamCaptureModeThreadLocal));
                moe::up(dx.get(), m, didx.get(), ex_inter, dact_g.get(), pol, ctx.stream.get(),
                        k_q4);
                moe::down(dact2.get(), m, didx.get(), dwts.get(), ex_inter, nullptr, nullptr,
                          dout_g.get(), nullptr, mws, pol, ctx.stream.get(), k_q4);
                CUDA_CHECK(cudaStreamEndCapture(ctx.stream.get(), &gr));
                CUDA_CHECK(cudaGraphInstantiate(&ge, gr, nullptr, nullptr, 0));
                CUDA_CHECK(cudaGraphLaunch(ge, ctx.stream.get()));
                ctx.sync();
                CUDA_CHECK(cudaGraphExecDestroy(ge));
                CUDA_CHECK(cudaGraphDestroy(gr));
                ok &= (dact_g.download() == dact.download() && dout_g.download() == got_out);
            }
        }
    }

    const moe::LaunchPolicy pol = nn::moe_policy(ctx.facts, ctx.paths);
    if (ctx.facts.has_fp8) {
        SEPPIA_TEST_CHECK(moe::wgemm_fp8_supported(weights::ExpertFormat::nvfp4,
                                                   weights::GateUpLayout::interleaved, true, pol,
                                                   k_q4));
        SEPPIA_TEST_CHECK(moe::wgemm_fp8_supported(weights::ExpertFormat::nvfp4,
                                                   weights::GateUpLayout::interleaved, false, pol,
                                                   k_q4));
    }

    auto run_prefill_mode = [&](int tokens, int mode) {
        std::vector<float> logits(static_cast<std::size_t>(tokens) * k_q4.experts);
        for (float& v : logits) v = static_cast<float>(rng.normal() * 2.0);
        for (int t = 0; t < tokens; ++t) {
            for (int e = k_e_alloc; e < k_q4.experts; ++e) {
                logits[static_cast<std::size_t>(t) * k_q4.experts + e] = -1e30f;
            }
        }
        const std::vector<float> x =
            randn_bf16(rng, static_cast<std::size_t>(tokens) * k_q4.hidden, 0.5);
        DeviceArray<float> d_logits(logits), d_wts(static_cast<std::size_t>(tokens) * k_q4.top_k);
        DeviceArray<int32_t> d_idx(static_cast<std::size_t>(tokens) * k_q4.top_k),
            d_counts(k_q4.experts);
        DeviceArray<uint16_t> d_x(to_bf16(x)),
            d_act(static_cast<std::size_t>(tokens) * k_q4.top_k * k_q4.inter),
            d_down(static_cast<std::size_t>(tokens) * k_q4.top_k * k_q4.hidden);
        CUDA_CHECK(cudaMemsetAsync(d_act.get(), 0xFF, d_act.bytes(), ctx.stream.get()));
        CUDA_CHECK(cudaMemsetAsync(d_down.get(), 0xFF, d_down.bytes(), ctx.stream.get()));

        const auto wb = moe::workspace_bytes(pol, 8, tokens, k_q4);
        DeviceArray<uint8_t> dscr(wb.scratch_bytes);
        DeviceArray<uint32_t> dcnt(std::max<std::size_t>(wb.counter_bytes / sizeof(uint32_t), 64));
        moe::Workspace mws{dscr.get(), dscr.bytes(), dcnt.get(), dcnt.bytes()};
        const moe::RouteWork work = moe::bind_route_work(mws, tokens, k_q4);

        moe::topk(d_logits.get(), nullptr, tokens, d_idx.get(), d_wts.get(), d_counts.get(),
                  ctx.stream.get(), k_q4, true);
        moe::route(d_idx.get(), tokens, work, ctx.stream.get());

        const char* tag = "bf16";
        if (mode == 0) {
            moe::wgemm_gate_up(ex_inter, d_x.get(), tokens, work, d_act.get(), pol,
                               ctx.stream.get());
            moe::wgemm_down(ex_inter, d_act.get(), tokens, work, d_down.get(), pol,
                            ctx.stream.get());
        } else if (mode == 1) {
            tag = "fp8";
            DeviceArray<uint8_t> d_xq(static_cast<std::size_t>(tokens) * k_q4.hidden),
                d_aq(static_cast<std::size_t>(tokens) * k_q4.top_k * k_q4.inter);
            DeviceArray<float> d_xs(static_cast<std::size_t>(tokens)),
                d_as(static_cast<std::size_t>(tokens) * k_q4.top_k);
            moe::quantize_fp8(d_x.get(), tokens, k_q4.hidden, d_xq.get(), d_xs.get(),
                              ctx.stream.get());
            moe::wgemm_gate_up_fp8(ex_inter, d_xq.get(), d_xs.get(), tokens, work, d_act.get(), pol,
                                   ctx.stream.get());
            moe::quantize_fp8(d_act.get(), tokens * k_q4.top_k, k_q4.inter, d_aq.get(), d_as.get(),
                              ctx.stream.get());
            moe::wgemm_down_fp8(ex_inter, d_aq.get(), d_as.get(), tokens, work, d_down.get(), pol,
                                ctx.stream.get());
        } else {
            tag = "int8";
            DeviceArray<int8_t> d_xq(static_cast<std::size_t>(tokens) * k_q4.hidden),
                d_aq(static_cast<std::size_t>(tokens) * k_q4.top_k * k_q4.inter);
            DeviceArray<float> d_xs(static_cast<std::size_t>(tokens)),
                d_as(static_cast<std::size_t>(tokens) * k_q4.top_k);
            moe::quantize_int8(d_x.get(), tokens, k_q4.hidden, d_xq.get(), d_xs.get(),
                               ctx.stream.get());
            moe::wgemm_gate_up_int8(ex_inter, d_xq.get(), d_xs.get(), tokens, work, d_act.get(),
                                    pol, ctx.stream.get());
            moe::quantize_int8(d_act.get(), tokens * k_q4.top_k, k_q4.inter, d_aq.get(), d_as.get(),
                               ctx.stream.get());
            moe::wgemm_down_int8(ex_inter, d_aq.get(), d_as.get(), tokens, work, d_down.get(), pol,
                                 ctx.stream.get());
        }
        ctx.sync();

        const auto idx = d_idx.download();
        const auto act_g = bf16_download(d_act);
        const auto dn_g = bf16_download(d_down);
        std::vector<int32_t> pdst(static_cast<std::size_t>(tokens) * k_q4.top_k);
        CUDA_CHECK(cudaMemcpy(pdst.data(), work.pair_dst, pdst.size() * sizeof(int32_t),
                              cudaMemcpyDeviceToHost));
        std::vector<int> pos_of(pdst.size());
        for (int pp = 0; pp < tokens * k_q4.top_k; ++pp) pos_of[pdst[pp]] = pp;

        std::vector<double> ref_a, ref_d;
        std::vector<float> got_a, got_d;
        const int step = std::max(1, tokens / 16);
        for (int t = 0; t < tokens; t += step) {
            for (int k = 0; k < k_q4.top_k; ++k) {
                const int dst = t * k_q4.top_k + k;
                const int pp = pos_of[dst];
                const int e = idx[dst];
                for (int i = 0; i < k_q4.inter; i += 17) {
                    const float* gr =
                        &w13.decoded_exact[(static_cast<std::size_t>(e) * 2 * k_q4.inter + 2 * i) *
                                           k_q4.hidden];
                    const float* ur =
                        &w13.decoded_exact[(static_cast<std::size_t>(e) * 2 * k_q4.inter + 2 * i +
                                            1) *
                                           k_q4.hidden];
                    double g = 0.0, u = 0.0;
                    for (int h = 0; h < k_q4.hidden; ++h) {
                        const double xv = x[static_cast<std::size_t>(t) * k_q4.hidden + h];
                        g += static_cast<double>(gr[h]) * xv;
                        u += static_cast<double>(ur[h]) * xv;
                    }
                    const double gv = rbf(g);
                    const double uv = rbf(u);
                    ref_a.push_back((gv / (1.0 + std::exp(-gv))) * uv);
                    got_a.push_back(act_g[static_cast<std::size_t>(pp) * k_q4.inter + i]);
                }
                for (int n = 0; n < k_q4.hidden; n += 29) {
                    const float* dr =
                        &w2.decoded_exact[(static_cast<std::size_t>(e) * k_q4.hidden + n) *
                                          k_q4.inter];
                    double y = 0.0;
                    for (int c = 0; c < k_q4.inter; ++c) {
                        y += static_cast<double>(dr[c]) *
                             act_g[static_cast<std::size_t>(pp) * k_q4.inter + c];
                    }
                    ref_d.push_back(y);
                    got_d.push_back(dn_g[static_cast<std::size_t>(dst) * k_q4.hidden + n]);
                }
            }
        }
        const double l2_a = rel_l2(got_a, ref_a);
        const double l2_d = rel_l2(got_d, ref_d);
        const double bar = (mode == 0) ? 0.008 : ((mode == 1) ? 0.04 : 0.02);
        const bool pass =
            std::isfinite(l2_a) && std::isfinite(l2_d) && l2_a <= bar && l2_d <= bar;
        std::printf("%s qwen4_nvfp4 wgemm_%s T=%d: up=%.5f dn=%.5f (bar=%.3f)\n",
                    pass ? "PASS" : "FAIL", tag, tokens, l2_a, l2_d, bar);
        ok &= pass;
    };

    for (int tokens : {64, 200, 600}) {
        run_prefill_mode(tokens, 0);
        if (moe::wgemm_fp8_supported(weights::ExpertFormat::nvfp4,
                                     weights::GateUpLayout::interleaved, true, pol, k_q4) &&
            moe::wgemm_fp8_supported(weights::ExpertFormat::nvfp4,
                                     weights::GateUpLayout::interleaved, false, pol, k_q4)) {
            run_prefill_mode(tokens, 1);
        }
        if (moe::wgemm_int8_supported(weights::ExpertFormat::nvfp4,
                                      weights::GateUpLayout::interleaved, true, pol, k_q4) &&
            moe::wgemm_int8_supported(weights::ExpertFormat::nvfp4,
                                      weights::GateUpLayout::interleaved, false, pol, k_q4)) {
            run_prefill_mode(tokens, 2);
        }
    }

    {
        constexpr int k_slots = k_q4.top_k;
        static_assert(k_slots < k_e_alloc);
        const std::size_t w13_stride = w13.codes->bytes() / k_e_alloc;
        const std::size_t w13_sc_stride = w13.scales->bytes() / k_e_alloc;
        const std::size_t w2_stride = w2.codes->bytes() / k_e_alloc;
        const std::size_t w2_sc_stride = w2.scales->bytes() / k_e_alloc;
        DeviceArray<uint8_t> c_w13(w13_stride * k_slots), c_w13_sc(w13_sc_stride * k_slots),
            c_w2(w2_stride * k_slots), c_w2_sc(w2_sc_stride * k_slots);
        DeviceArray<float> c_w13_fac(k_slots), c_w2_fac(k_slots);
        DeviceArray<uint8_t> d_table(moe::cache::bytes(k_e_alloc, k_slots));

        moe::cache::Table tab = moe::cache::bind(d_table.get(), k_e_alloc, k_slots);
        tab.planes[0] = {reinterpret_cast<const std::byte*>(w13.codes->get()),
                         reinterpret_cast<std::byte*>(c_w13.get()), w13_stride};
        tab.planes[1] = {reinterpret_cast<const std::byte*>(w13.scales->get()),
                         reinterpret_cast<std::byte*>(c_w13_sc.get()), w13_sc_stride};
        tab.planes[2] = {reinterpret_cast<const std::byte*>(w13.factor->get()),
                         reinterpret_cast<std::byte*>(c_w13_fac.get()), sizeof(float)};
        tab.planes[3] = {reinterpret_cast<const std::byte*>(w2.codes->get()),
                         reinterpret_cast<std::byte*>(c_w2.get()), w2_stride};
        tab.planes[4] = {reinterpret_cast<const std::byte*>(w2.scales->get()),
                         reinterpret_cast<std::byte*>(c_w2_sc.get()), w2_sc_stride};
        tab.planes[5] = {reinterpret_cast<const std::byte*>(w2.factor->get()),
                         reinterpret_cast<std::byte*>(c_w2_fac.get()), sizeof(float)};
        tab.plane_count = 6;
        moe::cache::seed(tab, ctx.stream.get());

        weights::Expert cached_ex = ex_inter;
        cached_ex.w13 = c_w13.get();
        cached_ex.w13_scale = c_w13_sc.get();
        cached_ex.w13_factor = c_w13_fac.get();
        cached_ex.w2 = c_w2.get();
        cached_ex.w2_scale = c_w2_sc.get();
        cached_ex.w2_factor = c_w2_fac.get();

        const std::vector<float> x = randn_bf16(rng, k_q4.hidden, 0.5);
        std::vector<float> wts(k_q4.top_k);
        for (float& v : wts) v = static_cast<float>(rng.uniform(0.2, 2.0));
        DeviceArray<uint16_t> dx(to_bf16(x)),
            dact_r(static_cast<std::size_t>(k_q4.top_k) * k_q4.inter),
            dact_c(static_cast<std::size_t>(k_q4.top_k) * k_q4.inter);
        DeviceArray<float> dwts(wts), dout_r(k_q4.hidden), dout_c(k_q4.hidden);
        const auto wb = moe::workspace_bytes(pol, 1, 0, k_q4);
        DeviceArray<uint8_t> dscr(std::max<std::size_t>(wb.scratch_bytes, 256));
        DeviceArray<uint32_t> dcnt(std::max<std::size_t>(wb.counter_bytes / sizeof(uint32_t), 64));
        CUDA_CHECK(cudaMemsetAsync(dcnt.get(), 0, dcnt.bytes(), ctx.stream.get()));
        moe::Workspace mws{dscr.get(), dscr.bytes(), dcnt.get(), dcnt.bytes()};

        bool cache_ok = true;
        for (int round = 0; round < 3; ++round) {
            std::vector<int32_t> idx(k_q4.top_k);
            for (int k = 0; k < k_q4.top_k; ++k) idx[k] = (round * 3 + k) % k_e_alloc;
            DeviceArray<int32_t> didx(idx), dslot(k_q4.top_k);
            CUDA_CHECK(cudaMemsetAsync(dout_r.get(), 0xFF, dout_r.bytes(), ctx.stream.get()));
            CUDA_CHECK(cudaMemsetAsync(dout_c.get(), 0xFF, dout_c.bytes(), ctx.stream.get()));
            moe::up(dx.get(), 1, didx.get(), ex_inter, dact_r.get(), pol, ctx.stream.get(), k_q4);
            moe::down(dact_r.get(), 1, didx.get(), dwts.get(), ex_inter, nullptr, nullptr,
                      dout_r.get(), nullptr, mws, pol, ctx.stream.get(), k_q4);

            moe::cache::remap(tab, didx.get(), k_q4.top_k, dslot.get(), ctx.stream.get());
            moe::cache::fill(tab, ctx.facts.sms, ctx.stream.get());
            moe::up(dx.get(), 1, dslot.get(), cached_ex, dact_c.get(), pol, ctx.stream.get(), k_q4);
            moe::down(dact_c.get(), 1, dslot.get(), dwts.get(), cached_ex, nullptr, nullptr,
                      dout_c.get(), nullptr, mws, pol, ctx.stream.get(), k_q4);
            ctx.sync();
            const auto gr = dout_r.download();
            const auto gc = dout_c.download();
            cache_ok &= (std::memcmp(gr.data(), gc.data(), gr.size() * sizeof(float)) == 0);
        }
        std::printf("%s qwen4_nvfp4 6-plane moe::cache parity (forced evictions)\n",
                    cache_ok ? "PASS" : "FAIL");
        ok &= cache_ok;
    }

    return ok;
}

std::vector<int32_t> make_routed_idx(int m, int topk, int experts, int target_unique, int base_offset) {
    std::vector<int32_t> pool;
    pool.reserve(static_cast<std::size_t>(target_unique));
    for (int i = 0; i < target_unique; ++i) {
        pool.push_back((base_offset + i) % experts);
    }
    std::vector<int32_t> idx(static_cast<std::size_t>(m) * topk, -1);
    int cur = 0;
    for (int k = 0; k < topk; ++k) {
        for (int t = 0; t < m; ++t) {
            if (cur < target_unique) {
                idx[static_cast<std::size_t>(t) * topk + k] = pool[static_cast<std::size_t>(cur++)];
            } else {
                for (int j = 0; j < target_unique; ++j) {
                    const int cand = pool[static_cast<std::size_t>((j + t * 3) % target_unique)];
                    bool dup = false;
                    for (int kk = 0; kk < k; ++kk) {
                        if (idx[static_cast<std::size_t>(t) * topk + kk] == cand) dup = true;
                    }
                    if (!dup) {
                        idx[static_cast<std::size_t>(t) * topk + k] = cand;
                        break;
                    }
                }
            }
        }
    }
    return idx;
}

template <class Fn>
double bench_stream_avg_us(Stream stream, int warmup, int iters, Fn&& fn, bool use_graph = false) {
    cudaEvent_t ev0 = nullptr;
    cudaEvent_t ev1 = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    for (int i = 0; i < warmup; ++i) fn(i);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (use_graph) {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        for (int i = 0; i < iters; ++i) fn(warmup + i);
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphLaunch(exec, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaEventRecord(ev0, stream));
        CUDA_CHECK(cudaGraphLaunch(exec, stream));
        CUDA_CHECK(cudaEventRecord(ev1, stream));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        CUDA_CHECK(cudaGraphExecDestroy(exec));
        CUDA_CHECK(cudaGraphDestroy(graph));
    } else {
        CUDA_CHECK(cudaEventRecord(ev0, stream));
        for (int i = 0; i < iters; ++i) fn(warmup + i);
        CUDA_CHECK(cudaEventRecord(ev1, stream));
        CUDA_CHECK(cudaEventSynchronize(ev1));
    }
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    return (static_cast<double>(ms) * 1000.0) / static_cast<double>(iters);
}

void run_moe_bench(const GpuContext& ctx) {
    constexpr std::size_t k_copy_bytes = 256ull * 1024ull * 1024ull;
    constexpr double k_spec_gbps = 1008.0;

    DeviceArray<uint8_t> copy_a(k_copy_bytes);
    DeviceArray<uint8_t> copy_b(k_copy_bytes);
    CUDA_CHECK(cudaMemsetAsync(copy_a.get(), 0x3c, k_copy_bytes, ctx.stream.get()));
    CUDA_CHECK(cudaMemsetAsync(copy_b.get(), 0x3c, k_copy_bytes, ctx.stream.get()));
    const double d2d_us = bench_stream_avg_us(ctx.stream.get(), 20, 30, [&](int) {
        CUDA_CHECK(cudaMemcpyAsync(copy_b.get(), copy_a.get(), k_copy_bytes,
                                   cudaMemcpyDeviceToDevice, ctx.stream.get()));
    });
    const double d2d_gbps = (2.0 * static_cast<double>(k_copy_bytes)) / (d2d_us * 1e3);
    std::printf("HBM D2D peak (256MiB R+W): %.2f us -> %.1f GB/s (%.1f%% of %.0f GB/s spec)\n",
                d2d_us, d2d_gbps, 100.0 * d2d_gbps / k_spec_gbps, k_spec_gbps);
    std::printf("GPU facts: sms=%d sm=%d.%d\n\n", ctx.facts.sms, ctx.facts.cc_major,
                ctx.facts.cc_minor);

    std::printf("%-32s | %8s | %9s | %7s | %7s | %9s | %9s\n",
                "Kernel (clean cold-L2 pool)", "Graph us", "GraphGB/s", "%D2D", "%1008", "Strm GB/s", "Warm GB/s");
    std::printf("---------------------------------+----------+-----------+---------+---------+-----------+----------\n");

    auto report = [&](const char* name, std::size_t uniq_bytes, int n_slots, auto&& fn) {
        const double graph_us = bench_stream_avg_us(ctx.stream.get(), n_slots, n_slots * 4,
                                                    [&](int it) { fn(it % n_slots); }, true);
        const double strm_us = bench_stream_avg_us(ctx.stream.get(), n_slots, n_slots * 4,
                                                   [&](int it) { fn(it % n_slots); }, false);
        const double warm_us = bench_stream_avg_us(ctx.stream.get(), 10, 40, [&](int) { fn(0); }, true);
        const double graph_gbps = static_cast<double>(uniq_bytes) / (graph_us * 1e3);
        const double strm_gbps = static_cast<double>(uniq_bytes) / (strm_us * 1e3);
        const double warm_gbps = static_cast<double>(uniq_bytes) / (warm_us * 1e3);
        std::printf("%-32s | %8.2f | %9.1f | %6.1f%% | %6.1f%% | %9.1f | %9.1f\n",
                    name, graph_us, graph_gbps, 100.0 * graph_gbps / d2d_gbps,
                    100.0 * graph_gbps / k_spec_gbps, strm_gbps, warm_gbps);
    };

    auto bench_pair = [&](const char* tag, const moe::Shape& sh, weights::ExpertFormat f_up,
                          weights::ExpertFormat f_dn, weights::GateUpLayout layout, int u8) {
        auto row_bytes = [](weights::ExpertFormat fmt, int cols) -> std::size_t {
            if (fmt == weights::ExpertFormat::nvfp4) return static_cast<std::size_t>(cols) / 2;
            if (fmt == weights::ExpertFormat::mxfp8 || fmt == weights::ExpertFormat::fp8_block) {
                return static_cast<std::size_t>(cols);
            }
            if (fmt == weights::ExpertFormat::iq4_xs) return static_cast<std::size_t>(cols / 256) * 136;
            if (fmt == weights::ExpertFormat::q4_k) return static_cast<std::size_t>(cols / 256) * 144;
            if (fmt == weights::ExpertFormat::q5_k) return static_cast<std::size_t>(cols / 256) * 176;
            if (fmt == weights::ExpertFormat::q6_k) return static_cast<std::size_t>(cols / 256) * 210;
            return static_cast<std::size_t>(cols) * 2;
        };
        auto scale_expert_bytes = [](weights::ExpertFormat fmt, int rows, int cols) -> std::size_t {
            if (fmt == weights::ExpertFormat::nvfp4) {
                return static_cast<std::size_t>(rows) * (static_cast<std::size_t>(cols) / 16);
            }
            if (fmt == weights::ExpertFormat::mxfp8) {
                return static_cast<std::size_t>(rows) * (static_cast<std::size_t>(cols) / 32);
            }
            if (fmt == weights::ExpertFormat::fp8_block) {
                return static_cast<std::size_t>(rows / 128) * static_cast<std::size_t>(cols / 128) *
                       sizeof(float);
            }
            return 0;
        };
        const std::size_t e_up_code = static_cast<std::size_t>(2 * sh.inter) * row_bytes(f_up, sh.hidden);
        const std::size_t e_up_sc = scale_expert_bytes(f_up, 2 * sh.inter, sh.hidden);
        const std::size_t e_dn_code = static_cast<std::size_t>(sh.hidden) * row_bytes(f_dn, sh.inter);
        const std::size_t e_dn_sc = scale_expert_bytes(f_dn, sh.hidden, sh.inter);

        const std::size_t cold_pool_bytes =
            std::max<std::size_t>(64ull << 20, 2 * static_cast<std::size_t>(ctx.facts.l2_bytes));
        const std::size_t single_dn_bytes =
            std::max<std::size_t>(1, static_cast<std::size_t>(sh.experts) * (e_dn_code + e_dn_sc));
        const int copies = static_cast<int>(
            std::max<std::size_t>(1, (cold_pool_bytes + single_dn_bytes - 1) / single_dn_bytes));
        std::vector<DeviceArray<uint8_t>> w13_pool, w2_pool;
        std::vector<std::optional<DeviceArray<uint8_t>>> w13_sc_pool, w2_sc_pool;
        std::vector<std::optional<DeviceArray<float>>> w13_f_pool, w2_f_pool;
        std::vector<weights::Expert> ex_pool;
        w13_pool.reserve(static_cast<std::size_t>(copies));
        w2_pool.reserve(static_cast<std::size_t>(copies));
        w13_sc_pool.resize(static_cast<std::size_t>(copies));
        w2_sc_pool.resize(static_cast<std::size_t>(copies));
        w13_f_pool.resize(static_cast<std::size_t>(copies));
        w2_f_pool.resize(static_cast<std::size_t>(copies));
        for (int c = 0; c < copies; ++c) {
            w13_pool.emplace_back(static_cast<std::size_t>(sh.experts) * e_up_code);
            w2_pool.emplace_back(static_cast<std::size_t>(sh.experts) * e_dn_code);
            CUDA_CHECK(cudaMemsetAsync(w13_pool.back().get(), 0x3c, w13_pool.back().bytes(), ctx.stream.get()));
            CUDA_CHECK(cudaMemsetAsync(w2_pool.back().get(), 0x3c, w2_pool.back().bytes(), ctx.stream.get()));
            if (e_up_sc > 0) {
                w13_sc_pool[static_cast<std::size_t>(c)].emplace(static_cast<std::size_t>(sh.experts) * e_up_sc);
                CUDA_CHECK(cudaMemsetAsync(w13_sc_pool[static_cast<std::size_t>(c)]->get(), 0x3c,
                                           w13_sc_pool[static_cast<std::size_t>(c)]->bytes(), ctx.stream.get()));
            }
            if (e_dn_sc > 0) {
                w2_sc_pool[static_cast<std::size_t>(c)].emplace(static_cast<std::size_t>(sh.experts) * e_dn_sc);
                CUDA_CHECK(cudaMemsetAsync(w2_sc_pool[static_cast<std::size_t>(c)]->get(), 0x3c,
                                           w2_sc_pool[static_cast<std::size_t>(c)]->bytes(), ctx.stream.get()));
            }
            if (f_up == weights::ExpertFormat::nvfp4) {
                w13_f_pool[static_cast<std::size_t>(c)].emplace(std::vector<float>(static_cast<std::size_t>(sh.experts), 0.01f));
            }
            if (f_dn == weights::ExpertFormat::nvfp4) {
                w2_f_pool[static_cast<std::size_t>(c)].emplace(std::vector<float>(static_cast<std::size_t>(sh.experts), 0.01f));
            }
            weights::Expert ex{};
            ex.w13 = w13_pool.back().get();
            ex.w13_scale = w13_sc_pool[static_cast<std::size_t>(c)] ? w13_sc_pool[static_cast<std::size_t>(c)]->get() : nullptr;
            ex.w13_factor = w13_f_pool[static_cast<std::size_t>(c)] ? w13_f_pool[static_cast<std::size_t>(c)]->get() : nullptr;
            ex.w2 = w2_pool.back().get();
            ex.w2_scale = w2_sc_pool[static_cast<std::size_t>(c)] ? w2_sc_pool[static_cast<std::size_t>(c)]->get() : nullptr;
            ex.w2_factor = w2_f_pool[static_cast<std::size_t>(c)] ? w2_f_pool[static_cast<std::size_t>(c)]->get() : nullptr;
            ex.w13_format = f_up;
            ex.w2_format = f_dn;
            ex.gate_up = layout;
            ex_pool.push_back(ex);
        }

        const bool is_inkling = (sh.hidden == 2304 && sh.inter == 1152 && sh.experts == 128);
        const std::vector<std::pair<int, int>> cases =
            is_inkling ? std::vector<std::pair<int, int>>{{1, sh.top_k}, {2, 14}, {4, 24}, {6, 31}, {8, u8}}
                       : std::vector<std::pair<int, int>>{{1, sh.top_k}, {2, 14}, {4, 24}, {8, u8}};
        for (const auto& [m, u] : cases) {
            const int sets_per_copy = std::max(1, sh.experts / u);
            const int total_slots = sets_per_copy * copies;
            std::vector<DeviceArray<int32_t>> didx_pool;
            didx_pool.reserve(static_cast<std::size_t>(sets_per_copy));
            for (int s = 0; s < sets_per_copy; ++s) {
                didx_pool.emplace_back(make_routed_idx(m, sh.top_k, sh.experts, u, s * u));
            }
            DeviceArray<uint16_t> dx(static_cast<std::size_t>(m) * sh.hidden);
            DeviceArray<uint16_t> dact(static_cast<std::size_t>(m) * sh.top_k * sh.inter);
            DeviceArray<float> dwts(std::vector<float>(static_cast<std::size_t>(m) * sh.top_k, 0.125f));
            DeviceArray<float> dout(static_cast<std::size_t>(m) * sh.hidden);
            CUDA_CHECK(cudaMemsetAsync(dx.get(), 0x3c, dx.bytes(), ctx.stream.get()));
            CUDA_CHECK(cudaMemsetAsync(dact.get(), 0x3c, dact.bytes(), ctx.stream.get()));

            const auto wb = moe::workspace_bytes(nn::moe_policy(ctx.facts, ctx.paths), m, 0, sh);
            DeviceArray<uint8_t> dscr(std::max<std::size_t>(wb.scratch_bytes, 256));
            DeviceArray<uint32_t> dcnt(std::max<std::size_t>(wb.counter_bytes / sizeof(uint32_t), 64));
            moe::Workspace mws{dscr.get(), dscr.bytes(), dcnt.get(), dcnt.bytes()};

            char label[64];
            std::snprintf(label, sizeof(label), "%s up M=%d (u=%d)", tag, m, u);
            report(label, static_cast<std::size_t>(u) * (e_up_code + e_up_sc), total_slots,
                   [&](int slot) {
                       const int c = slot / sets_per_copy;
                       const int s = slot % sets_per_copy;
                       moe::up(dx.get(), m, didx_pool[static_cast<std::size_t>(s)].get(),
                               ex_pool[static_cast<std::size_t>(c)], dact.get(),
                               nn::moe_policy(ctx.facts, ctx.paths), ctx.stream.get(), sh);
                   });

            std::snprintf(label, sizeof(label), "%s down M=%d (u=%d)", tag, m, u);
            report(label, static_cast<std::size_t>(u) * (e_dn_code + e_dn_sc), total_slots,
                   [&](int slot) {
                       const int c = slot / sets_per_copy;
                       const int s = slot % sets_per_copy;
                       moe::down(dact.get(), m, didx_pool[static_cast<std::size_t>(s)].get(),
                                 dwts.get(), ex_pool[static_cast<std::size_t>(c)], nullptr, nullptr,
                                 dout.get(), nullptr, mws, nn::moe_policy(ctx.facts, ctx.paths),
                                 ctx.stream.get(), sh);
                   });
        }
    };

    bench_pair("Qwen4 FP8_BLK u38", nn::moe_shape(ModelConfig::qwen4_35b_a3b()), weights::ExpertFormat::fp8_block,
               weights::ExpertFormat::fp8_block, weights::GateUpLayout::split, 38);
    bench_pair("Qwen4 IQ4_XS/Q4_K u38", nn::moe_shape(ModelConfig::qwen4_35b_a3b()), weights::ExpertFormat::iq4_xs,
               weights::ExpertFormat::q4_k, weights::GateUpLayout::split, 38);
    bench_pair("Qwen4 IQ4_XS/Q4_K", nn::moe_shape(ModelConfig::qwen4_35b_a3b()), weights::ExpertFormat::iq4_xs,
               weights::ExpertFormat::q4_k, weights::GateUpLayout::split, 54);
    bench_pair("Inkling NVFP4", moe::Shape{}, weights::ExpertFormat::nvfp4,
               weights::ExpertFormat::nvfp4, weights::GateUpLayout::interleaved, 35);
    bench_pair("Inkling MXFP8", moe::Shape{}, weights::ExpertFormat::mxfp8,
               weights::ExpertFormat::mxfp8, weights::GateUpLayout::interleaved, 35);
}

void run_prefill_wgemm_bench(const GpuContext& ctx) {
    constexpr moe::Shape k_q4 = nn::moe_shape(ModelConfig::qwen4_35b_a3b());
    constexpr moe::Shape k_i2{};
    const moe::LaunchPolicy pol = nn::moe_policy(ctx.facts, ctx.paths);
    std::printf("%-28s | %9s | %9s | %8s | %8s | %7s | %7s\n", "prefill wgemm", "up us", "down us",
                "up TOPS", "dn TOPS", "up GB/s", "dn GB/s");

    auto bench_tokens = [&](const char* name, const moe::Shape& sh, std::size_t up_w_bytes,
                            std::size_t dn_w_bytes, std::initializer_list<int> tok_list,
                            auto&& run_case) {
        Rng rng(4096);
        std::vector<float> bias(static_cast<std::size_t>(sh.experts));
        for (float& b : bias) b = static_cast<float>(rng.normal() * 0.7);
        for (int tokens : tok_list) {
            std::vector<float> logits(static_cast<std::size_t>(tokens) * sh.experts);
            for (std::size_t i = 0; i < logits.size(); ++i) {
                logits[i] = static_cast<float>(rng.normal()) + bias[i % bias.size()];
            }
            DeviceArray<float> d_logits(logits), d_wts(static_cast<std::size_t>(tokens) * sh.top_k);
            DeviceArray<int32_t> d_idx(static_cast<std::size_t>(tokens) * sh.top_k),
                d_counts(sh.experts);
            DeviceArray<uint16_t> d_x(static_cast<std::size_t>(tokens) * sh.hidden),
                d_act(static_cast<std::size_t>(tokens) * sh.top_k * sh.inter),
                d_down(static_cast<std::size_t>(tokens) * sh.top_k * sh.hidden);
            CUDA_CHECK(cudaMemsetAsync(d_x.get(), 0x3c, d_x.bytes(), ctx.stream.get()));
            const moe::WorkspaceBytes wb = moe::workspace_bytes(pol, 8, tokens, sh);
            DeviceArray<uint8_t> scratch(wb.scratch_bytes);
            DeviceArray<uint32_t> counters(std::max<std::size_t>(wb.counter_bytes / sizeof(uint32_t), 64));
            moe::Workspace ws{scratch.get(), scratch.bytes(), counters.get(), counters.bytes()};
            const moe::RouteWork work = moe::bind_route_work(ws, tokens, sh);
            moe::topk(d_logits.get(), nullptr, tokens, d_idx.get(), d_wts.get(), d_counts.get(),
                      ctx.stream.get(), sh, true);
            moe::route(d_idx.get(), tokens, work, ctx.stream.get());
            const auto [up_us, dn_us] = run_case(tokens, work, d_x, d_act, d_down);
            const double macs = static_cast<double>(tokens) * sh.top_k * 2.0 * sh.inter * sh.hidden;
            const double up_gb = static_cast<double>(up_w_bytes + d_act.bytes()) / 1e9;
            const double dn_gb = static_cast<double>(dn_w_bytes + d_down.bytes()) / 1e9;
            char label[64];
            std::snprintf(label, sizeof(label), "%s T=%d", name, tokens);
            std::printf("%-28s | %9.1f | %9.1f | %8.1f | %8.1f | %7.0f | %7.0f\n", label, up_us,
                        dn_us, 2.0 * macs / (up_us * 1e6), macs / (dn_us * 1e6),
                        up_gb / (up_us * 1e-6), dn_gb / (dn_us * 1e-6));
        }
    };

    auto run_fp8_case = [&](const char* name, const moe::Shape& sh, weights::ExpertFormat fmt,
                            weights::GateUpLayout layout, std::initializer_list<int> tok_list) {
        if (!moe::wgemm_fp8_supported(fmt, layout, true, pol, sh) ||
            !moe::wgemm_fp8_supported(fmt, weights::GateUpLayout::interleaved, false, pol, sh)) {
            return;
        }
        const bool is_nv4 = fmt == weights::ExpertFormat::nvfp4;
        const bool is_fb = fmt == weights::ExpertFormat::fp8_block;
        const std::size_t up_code_bytes = static_cast<std::size_t>(sh.experts) * 2 * sh.inter *
                                          static_cast<std::size_t>(is_nv4 ? sh.hidden / 2 : sh.hidden);
        const std::size_t dn_code_bytes = static_cast<std::size_t>(sh.experts) * sh.hidden *
                                          static_cast<std::size_t>(is_nv4 ? sh.inter / 2 : sh.inter);
        const std::size_t up_sc_bytes =
            is_fb ? static_cast<std::size_t>(sh.experts) * (2 * sh.inter / 128) * (sh.hidden / 128) * 4
                  : static_cast<std::size_t>(sh.experts) * 2 * sh.inter * (sh.hidden / (is_nv4 ? 16 : 32));
        const std::size_t dn_sc_bytes =
            is_fb ? static_cast<std::size_t>(sh.experts) * (sh.hidden / 128) * (sh.inter / 128) * 4
                  : static_cast<std::size_t>(sh.experts) * sh.hidden * (sh.inter / (is_nv4 ? 16 : 32));

        DeviceArray<uint8_t> w13(up_code_bytes), w2(dn_code_bytes);
        DeviceArray<uint8_t> w13_sc(up_sc_bytes), w2_sc(dn_sc_bytes);
        DeviceArray<float> w13_f(std::vector<float>(static_cast<std::size_t>(sh.experts), 0.01f));
        DeviceArray<float> w2_f(std::vector<float>(static_cast<std::size_t>(sh.experts), 0.01f));
        CUDA_CHECK(cudaMemsetAsync(w13.get(), 0x3c, w13.bytes(), ctx.stream.get()));
        CUDA_CHECK(cudaMemsetAsync(w2.get(), 0x3c, w2.bytes(), ctx.stream.get()));
        CUDA_CHECK(cudaMemsetAsync(w13_sc.get(), 0x3c, w13_sc.bytes(), ctx.stream.get()));
        CUDA_CHECK(cudaMemsetAsync(w2_sc.get(), 0x3c, w2_sc.bytes(), ctx.stream.get()));
        weights::Expert ex{};
        ex.w13 = w13.get();
        ex.w13_scale = w13_sc.get();
        ex.w13_factor = is_nv4 ? w13_f.get() : nullptr;
        ex.w2 = w2.get();
        ex.w2_scale = w2_sc.get();
        ex.w2_factor = is_nv4 ? w2_f.get() : nullptr;
        ex.w13_format = fmt;
        ex.w2_format = fmt;
        ex.gate_up = layout;

        bench_tokens(name, sh, up_code_bytes + up_sc_bytes, dn_code_bytes + dn_sc_bytes, tok_list,
                     [&](int tokens, const moe::RouteWork& work, const DeviceArray<uint16_t>& d_x,
                         DeviceArray<uint16_t>& d_act, DeviceArray<uint16_t>& d_down) {
                         DeviceArray<uint8_t> d_x_q(static_cast<std::size_t>(tokens) * sh.hidden),
                             d_act_q(static_cast<std::size_t>(tokens) * sh.top_k * sh.inter);
                         DeviceArray<float> d_x_sc(static_cast<std::size_t>(tokens)),
                             d_act_sc(static_cast<std::size_t>(tokens) * sh.top_k);
                         moe::quantize_fp8(d_x.get(), tokens, sh.hidden, d_x_q.get(), d_x_sc.get(),
                                           ctx.stream.get());
                         moe::wgemm_gate_up_fp8(ex, d_x_q.get(), d_x_sc.get(), tokens, work,
                                                d_act.get(), pol, ctx.stream.get());
                         moe::quantize_fp8(d_act.get(), tokens * sh.top_k, sh.inter, d_act_q.get(),
                                           d_act_sc.get(), ctx.stream.get());
                         const double up_us = bench_stream_avg_us(ctx.stream.get(), 3, 15, [&](int) {
                             moe::wgemm_gate_up_fp8(ex, d_x_q.get(), d_x_sc.get(), tokens, work,
                                                    d_act.get(), pol, ctx.stream.get());
                         }, true);
                         const double dn_us = bench_stream_avg_us(ctx.stream.get(), 3, 15, [&](int) {
                             moe::wgemm_down_fp8(ex, d_act_q.get(), d_act_sc.get(), tokens, work,
                                                 d_down.get(), pol, ctx.stream.get());
                         }, true);
                         return std::pair{up_us, dn_us};
                     });
    };

    auto run_q8_case = [&](const char* name, weights::ExpertFormat f_up, weights::ExpertFormat f_dn,
                           std::initializer_list<int> tok_list) {
        const weights::GateUpLayout layout = weights::GateUpLayout::split;
        const bool q8_up = moe::wgemm_q8_supported(f_up, layout, true, pol, k_q4);
        const bool q8_dn =
            moe::wgemm_q8_supported(f_dn, weights::GateUpLayout::interleaved, false, pol, k_q4);
        auto row_bytes = [](weights::ExpertFormat f, int cols) -> std::size_t {
            const auto st = f == weights::ExpertFormat::iq4_xs ? weights::Storage::iq4_xs
                          : (f == weights::ExpertFormat::q4_k  ? weights::Storage::q4_k
                          : (f == weights::ExpertFormat::q5_k  ? weights::Storage::q5_k
                                                               : weights::Storage::q6_k));
            return weights::storage_bytes(st, static_cast<std::size_t>(cols)).value();
        };
        const std::size_t up_bytes =
            static_cast<std::size_t>(k_q4.experts) * 2 * k_q4.inter * row_bytes(f_up, k_q4.hidden);
        const std::size_t dn_bytes =
            static_cast<std::size_t>(k_q4.experts) * k_q4.hidden * row_bytes(f_dn, k_q4.inter);
        DeviceArray<uint8_t> w13(up_bytes), w2(dn_bytes);
        CUDA_CHECK(cudaMemsetAsync(w13.get(), 0x3c, w13.bytes(), ctx.stream.get()));
        CUDA_CHECK(cudaMemsetAsync(w2.get(), 0x3c, w2.bytes(), ctx.stream.get()));
        weights::Expert ex{};
        ex.w13 = w13.get();
        ex.w2 = w2.get();
        ex.w13_format = f_up;
        ex.w2_format = f_dn;
        ex.gate_up = layout;

        bench_tokens(name, k_q4, up_bytes, dn_bytes, tok_list,
                     [&](int tokens, const moe::RouteWork& work, const DeviceArray<uint16_t>& d_x,
                         DeviceArray<uint16_t>& d_act, DeviceArray<uint16_t>& d_down) {
                         DeviceArray<int8_t> d_x_i8(static_cast<std::size_t>(tokens) * k_q4.hidden),
                             d_act_i8(static_cast<std::size_t>(tokens) * k_q4.top_k * k_q4.inter);
                         DeviceArray<float> d_x_ds(static_cast<std::size_t>(tokens) * (k_q4.hidden / 32) * 2),
                             d_act_ds(static_cast<std::size_t>(tokens) * k_q4.top_k * (k_q4.inter / 32) * 2);
                         if (q8_up) {
                             moe::quantize_q8(d_x.get(), tokens, k_q4.hidden, d_x_i8.get(),
                                              d_x_ds.get(), ctx.stream.get());
                             moe::wgemm_gate_up_q8(ex, d_x_i8.get(), d_x_ds.get(), tokens, work,
                                                   d_act.get(), pol, ctx.stream.get());
                         } else {
                             moe::wgemm_gate_up(ex, d_x.get(), tokens, work, d_act.get(), pol,
                                                ctx.stream.get());
                         }
                         if (q8_dn) {
                             moe::quantize_q8(d_act.get(), tokens * k_q4.top_k, k_q4.inter,
                                              d_act_i8.get(), d_act_ds.get(), ctx.stream.get());
                         }
                         const double up_us = bench_stream_avg_us(ctx.stream.get(), 3, 15, [&](int) {
                             if (q8_up) {
                                 moe::wgemm_gate_up_q8(ex, d_x_i8.get(), d_x_ds.get(), tokens, work,
                                                       d_act.get(), pol, ctx.stream.get());
                             } else {
                                 moe::wgemm_gate_up(ex, d_x.get(), tokens, work, d_act.get(), pol,
                                                    ctx.stream.get());
                             }
                         }, true);
                         const double dn_us = bench_stream_avg_us(ctx.stream.get(), 3, 15, [&](int) {
                             if (q8_dn) {
                                 moe::wgemm_down_q8(ex, d_act_i8.get(), d_act_ds.get(), tokens, work,
                                                    d_down.get(), pol, ctx.stream.get());
                             } else {
                                 moe::wgemm_down(ex, d_act.get(), tokens, work, d_down.get(), pol,
                                                 ctx.stream.get());
                             }
                         }, true);
                         return std::pair{up_us, dn_us};
                     });
    };

    auto run_nvfp4_case = [&](const char* name, const moe::Shape& sh,
                              std::initializer_list<int> tok_list) {
        if (!moe::wgemm_nvfp4_supported(weights::ExpertFormat::nvfp4,
                                        weights::GateUpLayout::interleaved, true, pol, sh) ||
            !moe::wgemm_nvfp4_supported(weights::ExpertFormat::nvfp4,
                                        weights::GateUpLayout::interleaved, false, pol, sh)) {
            return;
        }
        const std::size_t up_code_bytes =
            static_cast<std::size_t>(sh.experts) * 2 * sh.inter * (sh.hidden / 2);
        const std::size_t dn_code_bytes =
            static_cast<std::size_t>(sh.experts) * sh.hidden * (sh.inter / 2);
        const std::size_t up_sc_bytes =
            static_cast<std::size_t>(sh.experts) * 2 * sh.inter * (sh.hidden / 16);
        const std::size_t dn_sc_bytes =
            static_cast<std::size_t>(sh.experts) * sh.hidden * (sh.inter / 16);

        DeviceArray<uint8_t> w13(up_code_bytes), w2(dn_code_bytes);
        DeviceArray<uint8_t> w13_sc(up_sc_bytes), w2_sc(dn_sc_bytes);
        DeviceArray<float> w13_f(std::vector<float>(static_cast<std::size_t>(sh.experts), 0.01f));
        DeviceArray<float> w2_f(std::vector<float>(static_cast<std::size_t>(sh.experts), 0.01f));
        CUDA_CHECK(cudaMemsetAsync(w13.get(), 0x22, w13.bytes(), ctx.stream.get()));
        CUDA_CHECK(cudaMemsetAsync(w2.get(), 0x22, w2.bytes(), ctx.stream.get()));
        CUDA_CHECK(cudaMemsetAsync(w13_sc.get(), 0x38, w13_sc.bytes(), ctx.stream.get()));
        CUDA_CHECK(cudaMemsetAsync(w2_sc.get(), 0x38, w2_sc.bytes(), ctx.stream.get()));
        weights::Expert ex{};
        ex.w13 = w13.get();
        ex.w13_scale = w13_sc.get();
        ex.w13_factor = w13_f.get();
        ex.w2 = w2.get();
        ex.w2_scale = w2_sc.get();
        ex.w2_factor = w2_f.get();
        ex.w13_format = weights::ExpertFormat::nvfp4;
        ex.w2_format = weights::ExpertFormat::nvfp4;
        ex.gate_up = weights::GateUpLayout::interleaved;

        bench_tokens(
            name, sh, up_code_bytes + up_sc_bytes, dn_code_bytes + dn_sc_bytes, tok_list,
            [&](int tokens, const moe::RouteWork& work, const DeviceArray<uint16_t>& d_x,
                DeviceArray<uint16_t>& d_act, DeviceArray<uint16_t>& d_down) {
                DeviceArray<uint8_t> d_x_c(static_cast<std::size_t>(tokens) * (sh.hidden / 2));
                DeviceArray<uint8_t> d_x_s(static_cast<std::size_t>(tokens) * (sh.hidden / 16));
                DeviceArray<float> d_x_f(static_cast<std::size_t>(tokens));
                DeviceArray<uint8_t> d_a_c(static_cast<std::size_t>(tokens) * sh.top_k *
                                           (sh.inter / 2));
                DeviceArray<uint8_t> d_a_s(static_cast<std::size_t>(tokens) * sh.top_k *
                                           (sh.inter / 16));
                DeviceArray<float> d_a_f(static_cast<std::size_t>(tokens) * sh.top_k);
                moe::quantize_nvfp4(d_x.get(), tokens, sh.hidden, d_x_c.get(), d_x_s.get(),
                                    d_x_f.get(), ctx.stream.get());
                moe::wgemm_gate_up_nvfp4(ex, d_x_c.get(), d_x_s.get(), d_x_f.get(), tokens, work,
                                         d_act.get(), pol, ctx.stream.get());
                moe::quantize_nvfp4(d_act.get(), tokens * sh.top_k, sh.inter, d_a_c.get(),
                                    d_a_s.get(), d_a_f.get(), ctx.stream.get());
                const double up_us = bench_stream_avg_us(
                    ctx.stream.get(), 3, 15,
                    [&](int) {
                        moe::wgemm_gate_up_nvfp4(ex, d_x_c.get(), d_x_s.get(), d_x_f.get(), tokens,
                                                 work, d_act.get(), pol, ctx.stream.get());
                    },
                    true);
                const double dn_us = bench_stream_avg_us(
                    ctx.stream.get(), 3, 15,
                    [&](int) {
                        moe::wgemm_down_nvfp4(ex, d_a_c.get(), d_a_s.get(), d_a_f.get(), tokens,
                                              work, d_down.get(), pol, ctx.stream.get());
                    },
                    true);
                return std::pair{up_us, dn_us};
            });
    };

    run_nvfp4_case("qwen4 nvfp4 W4A4", k_q4, {64, 256, 512, 1024, 4096});
    run_fp8_case("qwen4 nvfp4 W4A8", k_q4, weights::ExpertFormat::nvfp4,
                 weights::GateUpLayout::interleaved, {64, 256, 512, 1024, 4096});
    run_nvfp4_case("inkling2 nvfp4 W4A4", k_i2, {64, 256, 512, 1024, 4096});
    run_fp8_case("inkling2 nvfp4 W4A8", k_i2, weights::ExpertFormat::nvfp4,
                 weights::GateUpLayout::interleaved, {64, 256, 512, 1024, 4096});
    run_fp8_case("qwen4 fp8_block", k_q4, weights::ExpertFormat::fp8_block,
                 weights::GateUpLayout::split, {512, 2048, 4096});
    run_q8_case("qwen4 q4_k/q6_k", weights::ExpertFormat::q4_k, weights::ExpertFormat::q6_k,
                {512, 2048, 4096});
    run_q8_case("qwen4 q5_k/q5_k", weights::ExpertFormat::q5_k, weights::ExpertFormat::q5_k,
                {512, 2048, 4096});
    run_q8_case("qwen4 iq4_xs/q4_k", weights::ExpertFormat::iq4_xs, weights::ExpertFormat::q4_k,
                {512, 2048, 4096});
    run_fp8_case("inkling2 mxfp8", k_i2, weights::ExpertFormat::mxfp8,
                 weights::GateUpLayout::interleaved, {512, 2048});
}

bool test_arbitrary_route_topk_combine(const GpuContext& ctx, Rng& rng) {
    bool ok = true;
    struct RouteCase {
        int hidden;
        int experts;
        int top_k;
        int tokens;
        bool use_softmax;
    };
    const RouteCase cases[] = {
        {1024, 8, 1, 32, true},
        {1024, 16, 2, 48, false},
        {1536, 32, 4, 64, true},
        {3072, 64, 6, 64, false},
        {1536, 512, 16, 32, true},
    };
    for (const RouteCase& tc : cases) {
        const moe::Shape sh{.hidden = tc.hidden,
                            .inter = 512,
                            .experts = tc.experts,
                            .top_k = tc.top_k,
                            .softcap_act = false};
        std::vector<float> logits(static_cast<std::size_t>(tc.tokens) * tc.experts);
        for (float& v : logits) v = static_cast<float>(rng.normal() * 1.5);
        std::vector<float> bias(tc.experts, 0.0f);
        if (!tc.use_softmax) {
            for (float& b : bias) b = static_cast<float>(rng.normal() * 0.25);
        }

        DeviceArray<float> d_logits(logits);
        DeviceArray<float> d_bias(bias);
        DeviceArray<int32_t> d_idx(static_cast<std::size_t>(tc.tokens) * tc.top_k);
        DeviceArray<float> d_wts(static_cast<std::size_t>(tc.tokens) * tc.top_k);
        DeviceArray<int32_t> d_counts(tc.experts);
        const moe::WorkspaceBytes wb =
            moe::workspace_bytes(nn::moe_policy(ctx.facts, ctx.paths), 1, tc.tokens, sh);
        DeviceArray<uint8_t> d_scr(wb.scratch_bytes);
        moe::Workspace ws{d_scr.get(), d_scr.bytes(), nullptr, 0};
        const moe::RouteWork work = moe::bind_route_work(ws, tc.tokens, sh);

        moe::topk(d_logits.get(), tc.use_softmax ? nullptr : d_bias.get(), tc.tokens, d_idx.get(),
                  d_wts.get(), d_counts.get(), ctx.stream.get(), sh, tc.use_softmax);
        moe::route(d_idx.get(), tc.tokens, work, ctx.stream.get());

        const std::vector<float> down_f =
            randn_bf16(rng, static_cast<std::size_t>(tc.tokens) * tc.top_k * tc.hidden, 0.25);
        DeviceArray<uint16_t> d_down(to_bf16(down_f));
        DeviceArray<uint16_t> d_out(static_cast<std::size_t>(tc.tokens) * tc.hidden);
        moe::combine(d_down.get(), d_wts.get(), tc.tokens, d_out.get(), ctx.stream.get(), sh);
        ctx.sync();

        const auto got_idx = d_idx.download();
        const auto got_wts = d_wts.download();
        const auto got_out = bf16_download(d_out);

        std::vector<int32_t> ref_counts(tc.experts, 0);
        bool topk_ok = true;
        for (int t = 0; t < tc.tokens; ++t) {
            std::vector<std::pair<double, int>> scored(tc.experts);
            std::vector<double> probs(tc.experts);
            if (tc.use_softmax) {
                double mx = -1e30;
                for (int e = 0; e < tc.experts; ++e) {
                    mx = std::max(mx, static_cast<double>(logits[static_cast<std::size_t>(t) * tc.experts + e]));
                }
                double sum = 0.0;
                for (int e = 0; e < tc.experts; ++e) {
                    probs[e] = std::exp(static_cast<double>(logits[static_cast<std::size_t>(t) * tc.experts + e]) - mx);
                    sum += probs[e];
                }
                for (int e = 0; e < tc.experts; ++e) {
                    probs[e] /= sum;
                    scored[e] = {probs[e], e};
                }
            } else {
                for (int e = 0; e < tc.experts; ++e) {
                    const double s =
                        1.0 / (1.0 + std::exp(-static_cast<double>(logits[static_cast<std::size_t>(t) * tc.experts + e])));
                    probs[e] = s;
                    scored[e] = {s + static_cast<double>(bias[e]), e};
                }
            }
            std::stable_sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });
            double psum = 0.0;
            for (int k = 0; k < tc.top_k; ++k) psum += probs[scored[k].second];
            const double scale = tc.use_softmax ? (1.0 / psum) : (static_cast<double>(tc.top_k) / (psum + 1e-20));
            for (int k = 0; k < tc.top_k; ++k) {
                const int slot = t * tc.top_k + k;
                const int want_e = scored[k].second;
                const double want_w = probs[want_e] * scale;
                if (got_idx[slot] != want_e || std::abs(got_wts[slot] - want_w) > 1e-4) topk_ok = false;
                ref_counts[want_e]++;
            }
        }

        int32_t tiles_n = 0;
        CUDA_CHECK(cudaMemcpy(&tiles_n, work.tiles_n, sizeof(int32_t), cudaMemcpyDeviceToHost));
        std::vector<moe::TileDesc> tiles(static_cast<std::size_t>(tiles_n));
        if (tiles_n > 0) {
            CUDA_CHECK(cudaMemcpy(tiles.data(), work.tiles, tiles.size() * sizeof(moe::TileDesc),
                                  cudaMemcpyDeviceToHost));
        }
        const int pairs = tc.tokens * tc.top_k;
        std::vector<int32_t> ptok(pairs), pdst(pairs);
        CUDA_CHECK(cudaMemcpy(ptok.data(), work.pair_token, pairs * sizeof(int32_t),
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(pdst.data(), work.pair_dst, pairs * sizeof(int32_t),
                              cudaMemcpyDeviceToHost));
        std::vector<int32_t> seen(pairs, 0);
        std::vector<int32_t> tile_counts(tc.experts, 0);
        bool route_ok = true;
        for (const moe::TileDesc& td : tiles) {
            if (td.expert < 0 || td.expert >= tc.experts || td.pairs <= 0) route_ok = false;
            tile_counts[td.expert] += td.pairs;
            for (int i = 0; i < td.pairs; ++i) {
                const int p = td.pair_begin + i;
                const int dst = pdst[p];
                if (dst < 0 || dst >= pairs || ptok[p] != dst / tc.top_k || got_idx[dst] != td.expert) {
                    route_ok = false;
                } else {
                    seen[dst]++;
                }
            }
        }
        for (int p = 0; p < pairs; ++p) {
            if (seen[p] != 1) route_ok = false;
        }
        if (tile_counts != ref_counts) route_ok = false;

        std::vector<double> ref_comb(static_cast<std::size_t>(tc.tokens) * tc.hidden, 0.0f);
        for (int t = 0; t < tc.tokens; ++t) {
            for (int c = 0; c < tc.hidden; ++c) {
                float acc = 0.0f;
                for (int k = 0; k < tc.top_k; ++k) {
                    const float w = got_wts[static_cast<std::size_t>(t) * tc.top_k + k];
                    const float v = down_f[(static_cast<std::size_t>(t) * tc.top_k + k) * tc.hidden + c];
                    acc += v * w;
                }
                ref_comb[static_cast<std::size_t>(t) * tc.hidden + c] = round_bf16_f32(acc);
            }
        }
        char label[96];
        std::snprintf(label, sizeof(label), "arb route/combine E=%d K=%d H=%d %s", tc.experts,
                      tc.top_k, tc.hidden, tc.use_softmax ? "softmax" : "sigmoid");
        const bool comb_ok = OracleCheck{label, 0.0, 0.0, 0.0}(got_out, ref_comb);
        std::printf("%s %s (topk=%d route=%d combine=%d)\n",
                    (topk_ok && route_ok && comb_ok) ? "PASS" : "FAIL", label, topk_ok ? 1 : 0,
                    route_ok ? 1 : 0, comb_ok ? 1 : 0);
        ok &= topk_ok && route_ok && comb_ok;
    }
    return ok;
}

bool test_topk_nonfinite(const GpuContext& ctx) {
    struct Case {
        int experts;
        int top_k;
        bool use_softmax;
    };
    const Case cases[] = {
        {128, 8, true},
        {128, 12, true},
        {320, 8, true},
        {128, 8, false},
        {320, 8, false},
    };
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -std::numeric_limits<float>::infinity();
    bool ok = true;
    for (const Case& tc : cases) {
        const int tokens = 5;
        moe::Shape sh{};
        sh.hidden = 64;
        sh.inter = 64;
        sh.experts = tc.experts;
        sh.top_k = tc.top_k;

        std::vector<float> logits(static_cast<std::size_t>(tokens) * tc.experts, 0.0f);
        for (int e = 0; e < tc.experts; ++e) {
            logits[static_cast<std::size_t>(0) * tc.experts + e] = qnan;
            logits[static_cast<std::size_t>(1) * tc.experts + e] = pinf;
            logits[static_cast<std::size_t>(2) * tc.experts + e] = ninf;
            logits[static_cast<std::size_t>(3) * tc.experts + e] = (e == 0) ? qnan : static_cast<float>(e % 7);
            logits[static_cast<std::size_t>(4) * tc.experts + e] = (e == 0) ? pinf : static_cast<float>(e % 7);
        }

        DeviceArray<float> d_logits(logits);
        DeviceArray<int32_t> d_idx(static_cast<std::size_t>(tokens) * tc.top_k);
        DeviceArray<float> d_wts(static_cast<std::size_t>(tokens) * tc.top_k);
        DeviceArray<int32_t> d_counts(static_cast<std::size_t>(tc.experts));
        const moe::WorkspaceBytes wb =
            moe::workspace_bytes(nn::moe_policy(ctx.facts, ctx.paths), 1, tokens, sh);
        DeviceArray<uint8_t> d_scr(wb.scratch_bytes);
        moe::Workspace ws{d_scr.get(), d_scr.bytes(), nullptr, 0};
        const moe::RouteWork work = moe::bind_route_work(ws, tokens, sh);

        moe::topk(d_logits.get(), nullptr, tokens, d_idx.get(), d_wts.get(), d_counts.get(),
                  ctx.stream.get(), sh, tc.use_softmax);
        moe::route(d_idx.get(), tokens, work, ctx.stream.get());
        const cudaError_t err = cudaStreamSynchronize(ctx.stream.get());
        SEPPIA_TEST_EQ(err, cudaSuccess);

        const auto got_idx = d_idx.download();
        const auto got_wts = d_wts.download();
        const auto got_counts = d_counts.download();
        std::vector<int32_t> exp_counts(tc.experts, 0);
        bool case_ok = true;
        for (int t = 0; t < tokens; ++t) {
            std::vector<uint8_t> seen(tc.experts, 0);
            for (int k = 0; k < tc.top_k; ++k) {
                const std::size_t off = static_cast<std::size_t>(t) * tc.top_k + k;
                const int32_t id = got_idx[off];
                const float w = got_wts[off];
                if (id < 0 || id >= tc.experts || seen[id] != 0) {
                    case_ok = false;
                } else {
                    seen[id] = 1;
                    exp_counts[id]++;
                }
                if (!std::isfinite(w) || w < 0.0f) case_ok = false;
            }
        }
        if (got_counts != exp_counts) case_ok = false;
        std::printf("%s topk nonfinite E=%d K=%d %s\n", case_ok ? "PASS" : "FAIL", tc.experts,
                    tc.top_k, tc.use_softmax ? "softmax" : "sigmoid");
        ok &= case_ok;
    }
    return ok;
}

bool test_arbitrary_decode(const GpuContext& ctx, Rng& rng, const moe::Shape& sh,
                           const ExpertMatrix& w13, const ExpertMatrix& w2,
                           weights::GateUpLayout layout, int m, bool test_conv = false) {
    const int e_pool = std::min(k_e_alloc, sh.experts);
    const auto x = randn_bf16(rng, static_cast<std::size_t>(m) * sh.hidden, 0.5);
    const auto idx = make_routing(rng, m, sh.top_k, e_pool);
    std::vector<float> wts(static_cast<std::size_t>(m) * sh.top_k);
    for (int mi = 0; mi < m; ++mi) {
        double s = 0.0;
        for (int k = 0; k < sh.top_k; ++k) {
            wts[mi * sh.top_k + k] = static_cast<float>(rng.uniform(0.2, 1.0));
            s += wts[mi * sh.top_k + k];
        }
        for (int k = 0; k < sh.top_k; ++k) wts[mi * sh.top_k + k] = static_cast<float>(wts[mi * sh.top_k + k] / s);
    }

    const weights::Expert ex = make_expert_desc(w13, w2, layout);
    const moe::LaunchPolicy pol = nn::moe_policy(ctx.facts, ctx.paths);
    DeviceArray<uint16_t> dx(to_bf16(x));
    DeviceArray<int32_t> didx(idx);
    DeviceArray<float> dwts(wts);
    DeviceArray<uint16_t> dact(static_cast<std::size_t>(m) * sh.top_k * sh.inter);
    DeviceArray<float> dout(static_cast<std::size_t>(m) * sh.hidden);
    moe::Workspace ws{};

    moe::up(dx.get(), m, didx.get(), ex, dact.get(), pol, ctx.stream.get(), sh);
    moe::down(dact.get(), m, didx.get(), dwts.get(), ex, nullptr, nullptr, dout.get(), nullptr, ws,
              pol, ctx.stream.get(), sh);
    ctx.sync();

    const auto got_act = bf16_download(dact);
    const auto got_out = dout.download();
    const bool split = layout == weights::GateUpLayout::split;
    const std::vector<double> ref_act = moe_up_ref(x, idx, w13, split, m, sh, true);
    const std::vector<double> ref_out = moe_down_ref(got_act, idx, wts, w2, m, sh);

    char lbl_up[128], lbl_dn[128];
    std::snprintf(lbl_up, sizeof(lbl_up), "arb up H%d/I%d/E%d/K%d %.*s/%s M=%d", sh.hidden, sh.inter,
                  sh.experts, sh.top_k, static_cast<int>(weights::name_of(w13.fmt).size()),
                  weights::name_of(w13.fmt).data(), split ? "split" : "inter", m);
    std::snprintf(lbl_dn, sizeof(lbl_dn), "arb down H%d/I%d/E%d/K%d %.*s M=%d", sh.hidden, sh.inter,
                  sh.experts, sh.top_k, static_cast<int>(weights::name_of(w2.fmt).size()),
                  weights::name_of(w2.fmt).data(), m);
    bool ok = OracleCheck{lbl_up, 2e-2, 5e-2, 1.0}(got_act, ref_act);
    ok &= OracleCheck{lbl_dn, 2e-2, 5e-2, 1.0}(got_out, ref_out);

    if (test_conv && m == 4) {
        std::vector<float> cw(static_cast<std::size_t>(sh.hidden) * 4);
        std::vector<float> cst(static_cast<std::size_t>(3) * sh.hidden);
        for (float& v : cw) v = static_cast<float>(rng.normal() * 0.25);
        for (float& v : cst) v = static_cast<float>(rng.normal() * 0.5);
        DeviceArray<float> dcw(cw), dcst(cst), dhist(static_cast<std::size_t>(m) * sh.hidden);
        DeviceArray<float> dout_c(static_cast<std::size_t>(m) * sh.hidden);
        moe::down(dact.get(), m, didx.get(), dwts.get(), ex, dcw.get(), dcst.get(), dout_c.get(),
                  dhist.get(), ws, pol, ctx.stream.get(), sh);
        ctx.sync();
        const auto got_co = dout_c.download();
        const auto got_cs = dcst.download();
        const auto got_ch = dhist.download();
        const double inv_sqrt5 = 1.0 / std::sqrt(5.0);
        std::vector<double> ref_co(static_cast<std::size_t>(m) * sh.hidden);
        std::vector<double> ref_cs(static_cast<std::size_t>(3) * sh.hidden);
        for (int h = 0; h < sh.hidden; ++h) {
            double ext[7] = {cst[h], cst[sh.hidden + h], cst[2 * sh.hidden + h],
                             got_ch[h], got_ch[sh.hidden + h], got_ch[2 * sh.hidden + h],
                             got_ch[3 * sh.hidden + h]};
            for (int mi = 0; mi < m; ++mi) {
                const double c = cw[4 * h + 0] * ext[mi] + cw[4 * h + 1] * ext[mi + 1] +
                                 cw[4 * h + 2] * ext[mi + 2] + cw[4 * h + 3] * ext[mi + 3];
                ref_co[static_cast<std::size_t>(mi) * sh.hidden + h] =
                    static_cast<float>((c + ext[mi + 3]) * inv_sqrt5);
            }
            for (int j = 0; j < 3; ++j) ref_cs[static_cast<std::size_t>(j) * sh.hidden + h] = static_cast<float>(ext[m + j]);
        }
        ok &= OracleCheck{"arb down conv_out", 1e-4, 1e-4, 1.0}(got_co, ref_co);
        ok &= OracleCheck{"arb down conv_state", 0.0, 0.0, 0.0}(got_cs, ref_cs);
    }
    return ok;
}

bool test_arbitrary_prefill(const GpuContext& ctx, Rng& rng, const moe::Shape& sh,
                            const ExpertMatrix& w13, const ExpertMatrix& w2,
                            weights::GateUpLayout layout, int tokens) {
    const int e_pool = std::min(k_e_alloc, sh.experts);
    const auto x = randn_bf16(rng, static_cast<std::size_t>(tokens) * sh.hidden, 0.5);
    std::vector<float> logits(static_cast<std::size_t>(tokens) * sh.experts, -100.0f);
    for (int t = 0; t < tokens; ++t) {
        for (int e = 0; e < e_pool; ++e) {
            logits[static_cast<std::size_t>(t) * sh.experts + e] = static_cast<float>(rng.normal());
        }
    }

    const weights::Expert ex = make_expert_desc(w13, w2, layout);
    const moe::LaunchPolicy pol = nn::moe_policy(ctx.facts, ctx.paths);
    const moe::WorkspaceBytes wb = moe::workspace_bytes(pol, 8, tokens, sh);
    DeviceArray<uint8_t> d_scr(wb.scratch_bytes);
    moe::Workspace ws{d_scr.get(), d_scr.bytes(), nullptr, 0};
    const moe::RouteWork work = moe::bind_route_work(ws, tokens, sh);

    DeviceArray<uint16_t> d_x(to_bf16(x));
    DeviceArray<float> d_logits(logits);
    DeviceArray<int32_t> d_idx(static_cast<std::size_t>(tokens) * sh.top_k);
    DeviceArray<float> d_wts(static_cast<std::size_t>(tokens) * sh.top_k);
    DeviceArray<int32_t> d_counts(sh.experts);
    DeviceArray<uint16_t> d_act(static_cast<std::size_t>(tokens) * sh.top_k * sh.inter);
    DeviceArray<uint16_t> d_down(static_cast<std::size_t>(tokens) * sh.top_k * sh.hidden);
    DeviceArray<uint16_t> d_out(static_cast<std::size_t>(tokens) * sh.hidden);

    moe::topk(d_logits.get(), nullptr, tokens, d_idx.get(), d_wts.get(), d_counts.get(),
              ctx.stream.get(), sh, true);
    moe::route(d_idx.get(), tokens, work, ctx.stream.get());
    moe::wgemm_gate_up(ex, d_x.get(), tokens, work, d_act.get(), pol, ctx.stream.get());
    moe::wgemm_down(ex, d_act.get(), tokens, work, d_down.get(), pol, ctx.stream.get());
    moe::combine(d_down.get(), d_wts.get(), tokens, d_out.get(), ctx.stream.get(), sh);
    ctx.sync();

    const auto got_idx = d_idx.download();
    const auto got_wts = d_wts.download();
    const auto got_out = bf16_download(d_out);
    const bool split = layout == weights::GateUpLayout::split;

    const std::vector<double> ref_act = moe_up_ref(x, got_idx, w13, split, tokens, sh, true);
    const std::vector<double> ref_out = moe_down_ref(ref_act, got_idx, got_wts, w2, tokens, sh);

    char lbl[128];
    const double rl_bf = rel_l2(got_out, ref_out);
    bool ok = rl_bf <= 0.006;
    std::snprintf(lbl, sizeof(lbl), "arb prefill(bf16) H%d/I%d/E%d/K%d %.*s/%s T=%d", sh.hidden,
                  sh.inter, sh.experts, sh.top_k, static_cast<int>(weights::name_of(w13.fmt).size()),
                  weights::name_of(w13.fmt).data(), split ? "split" : "inter", tokens);
    std::printf("%s %s: rel_l2=%.5f (bar=0.006)\n", ok ? "PASS" : "FAIL", lbl, rl_bf);

    auto run_8bit = [&](auto q_tag, const char* qname, double bar, auto quant_fn, auto up_fn,
                        auto dn_fn) {
        using QT = decltype(q_tag);
        DeviceArray<QT> d_xq(static_cast<std::size_t>(tokens) * sh.hidden);
        DeviceArray<float> d_xs(tokens);
        DeviceArray<QT> d_aq(static_cast<std::size_t>(tokens) * sh.top_k * sh.inter);
        DeviceArray<float> d_as(static_cast<std::size_t>(tokens) * sh.top_k);
        DeviceArray<uint16_t> d_act8(static_cast<std::size_t>(tokens) * sh.top_k * sh.inter);
        DeviceArray<uint16_t> d_dn8(static_cast<std::size_t>(tokens) * sh.top_k * sh.hidden);
        DeviceArray<uint16_t> d_out8(static_cast<std::size_t>(tokens) * sh.hidden);
        quant_fn(d_x.get(), tokens, sh.hidden, d_xq.get(), d_xs.get(), ctx.stream.get());
        up_fn(ex, d_xq.get(), d_xs.get(), tokens, work, d_act8.get(), pol, ctx.stream.get());
        quant_fn(d_act8.get(), tokens * sh.top_k, sh.inter, d_aq.get(), d_as.get(),
                 ctx.stream.get());
        dn_fn(ex, d_aq.get(), d_as.get(), tokens, work, d_dn8.get(), pol, ctx.stream.get());
        moe::combine(d_dn8.get(), d_wts.get(), tokens, d_out8.get(), ctx.stream.get(), sh);
        ctx.sync();
        const double rl8 = rel_l2(bf16_download(d_out8), ref_out);
        const bool pass8 = rl8 <= bar;
        std::snprintf(lbl, sizeof(lbl), "arb prefill(%s) H%d/I%d/E%d/K%d %.*s T=%d", qname,
                      sh.hidden, sh.inter, sh.experts, sh.top_k,
                      static_cast<int>(weights::name_of(w13.fmt).size()),
                      weights::name_of(w13.fmt).data(), tokens);
        std::printf("%s %s: rel_l2=%.5f (bar=%.3f)\n", pass8 ? "PASS" : "FAIL", lbl, rl8, bar);
        ok &= pass8;
    };

    if (moe::wgemm_fp8_supported(w13.fmt, layout, true, pol, sh) &&
        moe::wgemm_fp8_supported(w2.fmt, weights::GateUpLayout::interleaved, false, pol, sh)) {
        run_8bit(uint8_t{}, "fp8", 0.065, moe::quantize_fp8, moe::wgemm_gate_up_fp8,
                 moe::wgemm_down_fp8);
    }
    if (moe::wgemm_int8_supported(w13.fmt, layout, true, pol, sh) &&
        moe::wgemm_int8_supported(w2.fmt, weights::GateUpLayout::interleaved, false, pol, sh)) {
        run_8bit(int8_t{}, "int8", 0.035, moe::quantize_int8, moe::wgemm_gate_up_int8,
                 moe::wgemm_down_int8);
    }
    return ok;
}
bool test_moe_s8tc_suite(const GpuContext& ctx, Rng& rng) {
    bool ok = true;
    const cudaStream_t stream = ctx.stream.get();
    const moe::LaunchPolicy pol = nn::moe_policy(ctx.facts);

    auto repack_and_verify_bit_exact = [&](const ExpertMatrix& src) -> DeviceArray<uint8_t> {
        std::vector<uint8_t> host_buf = src.codes->download();
        DeviceArray<uint8_t> dev_buf(host_buf);
        weights::repack_moe_s8tc_host_inplace(host_buf.data(), k_e_alloc, src.rows, src.cols,
                                              src.fmt);
        moe::repack_s8tc_inplace(dev_buf.get(), k_e_alloc, src.rows, src.cols, src.fmt, stream);
        ctx.sync();
        const std::vector<uint8_t> gpu_buf = dev_buf.download();
        const bool same = (host_buf.size() == gpu_buf.size()) &&
                          (std::memcmp(host_buf.data(), gpu_buf.data(), host_buf.size()) == 0);
        std::printf("%s s8tc repack CPU==GPU %.*s [%d, %d]\n", same ? "PASS" : "FAIL",
                    static_cast<int>(weights::name_of(src.fmt).size()),
                    weights::name_of(src.fmt).data(), src.rows, src.cols);
        ok &= same;
        return dev_buf;
    };

    auto verify_dequant_s8tc = [&](const ExpertMatrix& src, const DeviceArray<uint8_t>& packed) {
        const std::vector<int32_t> experts = {k_e_alloc - 1, 0, 3};
        DeviceArray<int32_t> de(experts);
        DeviceArray<uint16_t> out_row(experts.size() * src.rows * src.cols);
        DeviceArray<uint16_t> out_s8(experts.size() * src.rows * src.cols);
        moe::dequant_experts(src.codes->get(), nullptr, nullptr, de.get(),
                             static_cast<int>(experts.size()), src.rows, src.cols, src.fmt,
                             out_row.get(), stream, weights::ExpertLayout::row_major);
        moe::dequant_experts(packed.get(), nullptr, nullptr, de.get(),
                             static_cast<int>(experts.size()), src.rows, src.cols, src.fmt,
                             out_s8.get(), stream, weights::ExpertLayout::s8tc_16x256);
        ctx.sync();
        const auto r_bits = out_row.download();
        const auto s_bits = out_s8.download();
        std::size_t bad = 0;
        for (std::size_t i = 0; i < r_bits.size(); ++i) {
            if (r_bits[i] != s_bits[i]) ++bad;
        }
        std::printf("%s s8tc dequant_experts %.*s [%d, %d]: %zu bit mismatches\n",
                    bad == 0 ? "PASS" : "FAIL",
                    static_cast<int>(weights::name_of(src.fmt).size()),
                    weights::name_of(src.fmt).data(), src.rows, src.cols, bad);
        ok &= (bad == 0);
    };

    auto compare_decode = [&](const moe::Shape& sh, const ExpertMatrix& w13,
                              const DeviceArray<uint8_t>& w13_p, const ExpertMatrix& w2,
                              const DeviceArray<uint8_t>* w2_p, weights::GateUpLayout gate_up,
                              int m, bool with_conv, bool with_tree, bool disable_split_u) {
        const std::vector<float> x = randn_bf16(rng, static_cast<std::size_t>(m) * sh.hidden, 1.0);
        const std::vector<int32_t> idx = make_routing(rng, m, sh.top_k, k_e_alloc);
        std::vector<float> wts(static_cast<std::size_t>(m) * sh.top_k);
        for (float& w : wts) w = static_cast<float>(rng.uniform(0.05, 0.25));
        std::vector<float> conv_w(static_cast<std::size_t>(sh.hidden) * 4u, 0.0f);
        std::vector<float> conv_st0(static_cast<std::size_t>(sh.hidden) * 3u, 0.0f);
        if (with_conv) {
            for (float& v : conv_w) v = static_cast<float>(rng.uniform(-0.15, 0.15));
            for (float& v : conv_st0) v = static_cast<float>(rng.uniform(-0.2, 0.2));
        }
        std::vector<uint8_t> tree_h(static_cast<std::size_t>(m), 0u);
        if (with_tree) {
            for (int t = 1; t < m; ++t) tree_h[t] = static_cast<uint8_t>((1u << t) - 1u);
        }

        DeviceArray<uint16_t> dx(to_bf16(x));
        DeviceArray<int32_t> didx(idx);
        DeviceArray<float> dwts(wts), dcw(conv_w);
        DeviceArray<uint8_t> dtree(tree_h);

        auto run_one = [&](bool use_s8tc, std::vector<float>& act_out, std::vector<float>& dn_out,
                           std::vector<float>& hist_out) {
            weights::Expert ex = make_expert_desc(w13, w2, gate_up);
            if (use_s8tc) {
                ex.w13 = w13_p.get();
                ex.w13_layout = weights::ExpertLayout::s8tc_16x256;
                if (w2_p != nullptr) {
                    ex.w2 = w2_p->get();
                    ex.w2_layout = weights::ExpertLayout::s8tc_16x256;
                }
            }
            const auto wb = moe::workspace_bytes(pol, m, 0, sh);
            DeviceArray<uint8_t> dscr(std::max<std::size_t>(wb.scratch_bytes, 256u));
            DeviceArray<uint32_t> dcnt(std::max<std::size_t>(wb.counter_bytes, 256u) /
                                       sizeof(uint32_t));
            CUDA_CHECK(cudaMemsetAsync(dcnt.get(), 0, dcnt.bytes(), stream));
            moe::Workspace ws{dscr.get(), dscr.bytes(), disable_split_u ? nullptr : dcnt.get(),
                              disable_split_u ? std::size_t{0} : dcnt.bytes()};
            DeviceArray<uint16_t> dact(static_cast<std::size_t>(m) * sh.top_k * sh.inter);
            DeviceArray<float> dout(static_cast<std::size_t>(m) * sh.hidden);
            DeviceArray<float> dcs(conv_st0);
            DeviceArray<float> dhist(static_cast<std::size_t>(m) * sh.hidden);
            moe::up(dx.get(), m, didx.get(), ex, dact.get(), pol, stream, sh);
            const float* cw_p = with_conv ? dcw.get() : nullptr;
            float* cs_p = with_conv ? dcs.get() : nullptr;
            float* hi_p = with_conv ? dhist.get() : nullptr;
            if (with_tree && m > 1) {
                moe::down_tree(dact.get(), m, didx.get(), dwts.get(), ex, cw_p, cs_p, dout.get(),
                               hi_p, dtree.get(), ws, pol, stream, sh);
            } else {
                moe::down(dact.get(), m, didx.get(), dwts.get(), ex, cw_p, cs_p, dout.get(), hi_p,
                          ws, pol, stream, sh);
            }
            ctx.sync();
            act_out = bf16_download(dact);
            dn_out = dout.download();
            if (with_conv) hist_out = dhist.download();
        };

        std::vector<float> act_ref, dn_ref, hi_ref;
        std::vector<float> act_got, dn_got, hi_got;
        run_one(false, act_ref, dn_ref, hi_ref);
        run_one(true, act_got, dn_got, hi_got);

        auto rel_l2 = [](const std::vector<float>& a, const std::vector<float>& b) {
            double num = 0.0, den = 0.0;
            for (std::size_t i = 0; i < a.size(); ++i) {
                const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
                num += d * d;
                den += static_cast<double>(b[i]) * static_cast<double>(b[i]);
            }
            return std::sqrt(num / std::max(den, 1e-12));
        };
        const double up_err = rel_l2(act_got, act_ref);
        const double dn_err = rel_l2(dn_got, dn_ref);
        const double hi_err = with_conv ? rel_l2(hi_got, hi_ref) : 0.0;
        const bool pass = up_err < 0.035 && dn_err < 0.035 && hi_err < 0.035;
        std::printf("%s s8tc decode %.*s/%.*s %s H=%d I=%d m=%d conv=%d tree=%d no_sp=%d: "
                    "up_rel=%.4f dn_rel=%.4f\n",
                    pass ? "PASS" : "FAIL", static_cast<int>(weights::name_of(w13.fmt).size()),
                    weights::name_of(w13.fmt).data(),
                    static_cast<int>(weights::name_of(w2.fmt).size()),
                    weights::name_of(w2.fmt).data(),
                    gate_up == weights::GateUpLayout::split ? "split" : "inter", sh.hidden,
                    sh.inter, m, int(with_conv), int(with_tree), int(disable_split_u), up_err,
                    dn_err);
        ok &= pass;
    };

    auto compare_prefill = [&](const moe::Shape& sh, const ExpertMatrix& w13,
                               const DeviceArray<uint8_t>& w13_p, const ExpertMatrix& w2,
                               const DeviceArray<uint8_t>& w2_p, weights::GateUpLayout gate_up,
                               int tokens, bool use_bf16_delta) {
        const std::vector<float> x =
            randn_bf16(rng, static_cast<std::size_t>(tokens) * sh.hidden, 1.0);
        const std::vector<int32_t> idx = make_routing(rng, tokens, sh.top_k, k_e_alloc);
        std::vector<float2> delta_h;
        if (use_bf16_delta) {
            delta_h.resize(static_cast<std::size_t>(tokens) * sh.top_k * sh.inter);
            for (float2& v : delta_h) {
                v = make_float2(static_cast<float>(rng.uniform(-0.08, 0.08)),
                                static_cast<float>(rng.uniform(-0.08, 0.08)));
            }
        }
        DeviceArray<uint16_t> dx(to_bf16(x));
        DeviceArray<int32_t> didx(idx);
        DeviceArray<float2> ddelta(use_bf16_delta ? delta_h : std::vector<float2>(1));
        DeviceArray<uint8_t> dws(moe::route_scratch_bytes(tokens, sh));
        const moe::RouteWork work = moe::bind_route_work({dws.get(), dws.bytes()}, tokens, sh);
        moe::route(didx.get(), tokens, work, stream);

        auto run_prefill_one = [&](bool use_s8tc, std::vector<float>& act_out,
                                   std::vector<float>& dn_out) {
            weights::Expert ex = make_expert_desc(w13, w2, gate_up);
            if (use_s8tc) {
                ex.w13 = w13_p.get();
                ex.w13_layout = weights::ExpertLayout::s8tc_16x256;
                ex.w2 = w2_p.get();
                ex.w2_layout = weights::ExpertLayout::s8tc_16x256;
            }
            DeviceArray<uint16_t> dact(static_cast<std::size_t>(tokens) * sh.top_k * sh.inter);
            DeviceArray<uint16_t> ddn(static_cast<std::size_t>(tokens) * sh.top_k * sh.hidden);
            if (use_bf16_delta) {
                moe::wgemm_gate_up(ex, dx.get(), tokens, work, dact.get(), pol, stream,
                                   ddelta.get());
                moe::wgemm_down(ex, dact.get(), tokens, work, ddn.get(), pol, stream);
            } else {
                DeviceArray<int8_t> dxi(static_cast<std::size_t>(tokens) * sh.hidden);
                DeviceArray<float> dxds(static_cast<std::size_t>(tokens) * (sh.hidden / 32) * 2u);
                moe::quantize_q8(dx.get(), tokens, sh.hidden, dxi.get(), dxds.get(), stream);
                moe::wgemm_gate_up_q8(ex, dxi.get(), dxds.get(), tokens, work, dact.get(), pol,
                                      stream);
                const int pairs = tokens * sh.top_k;
                DeviceArray<int8_t> dai(static_cast<std::size_t>(pairs) * sh.inter);
                DeviceArray<float> dads(static_cast<std::size_t>(pairs) * (sh.inter / 32) * 2u);
                moe::quantize_q8(dact.get(), pairs, sh.inter, dai.get(), dads.get(), stream);
                moe::wgemm_down_q8(ex, dai.get(), dads.get(), tokens, work, ddn.get(), pol, stream);
            }
            ctx.sync();
            act_out = bf16_download(dact);
            dn_out = bf16_download(ddn);
        };

        std::vector<float> act_ref, dn_ref, act_got, dn_got;
        run_prefill_one(false, act_ref, dn_ref);
        run_prefill_one(true, act_got, dn_got);

        double up_max = 0.0, dn_max = 0.0;
        for (std::size_t i = 0; i < act_ref.size(); ++i) {
            up_max = std::max(up_max, std::abs(static_cast<double>(act_got[i] - act_ref[i])));
        }
        for (std::size_t i = 0; i < dn_ref.size(); ++i) {
            dn_max = std::max(dn_max, std::abs(static_cast<double>(dn_got[i] - dn_ref[i])));
        }
        const bool pass = up_max <= 1e-2 && dn_max <= 1e-2;
        std::printf("%s s8tc prefill_%s %.*s/%.*s %s T=%d: up_max=%.5f dn_max=%.5f\n",
                    pass ? "PASS" : "FAIL", use_bf16_delta ? "bf16_delta" : "q8",
                    static_cast<int>(weights::name_of(w13.fmt).size()),
                    weights::name_of(w13.fmt).data(),
                    static_cast<int>(weights::name_of(w2.fmt).size()),
                    weights::name_of(w2.fmt).data(),
                    gate_up == weights::GateUpLayout::split ? "split" : "inter", tokens, up_max,
                    dn_max);
        ok &= pass;
    };

    constexpr moe::Shape k_q4 = nn::moe_shape(ModelConfig::qwen4_35b_a3b());
    const ExpertMatrix q4_w13_iq =
        make_expert_matrix(rng, 2 * k_q4.inter, k_q4.hidden, weights::ExpertFormat::iq4_xs, 0.03);
    const ExpertMatrix q4_w2_iq =
        make_expert_matrix(rng, k_q4.hidden, k_q4.inter, weights::ExpertFormat::iq4_xs, 0.03);
    const ExpertMatrix q4_w13_q4k =
        make_expert_matrix(rng, 2 * k_q4.inter, k_q4.hidden, weights::ExpertFormat::q4_k, 0.03);
    const ExpertMatrix q4_w2_q4k =
        make_expert_matrix(rng, k_q4.hidden, k_q4.inter, weights::ExpertFormat::q4_k, 0.03);

    const DeviceArray<uint8_t> q4_w13_iq_p = repack_and_verify_bit_exact(q4_w13_iq);
    const DeviceArray<uint8_t> q4_w2_iq_p = repack_and_verify_bit_exact(q4_w2_iq);
    const DeviceArray<uint8_t> q4_w13_q4k_p = repack_and_verify_bit_exact(q4_w13_q4k);
    const DeviceArray<uint8_t> q4_w2_q4k_p = repack_and_verify_bit_exact(q4_w2_q4k);

    verify_dequant_s8tc(q4_w13_iq, q4_w13_iq_p);
    verify_dequant_s8tc(q4_w2_q4k, q4_w2_q4k_p);

    for (int m : {1, 2, 4, 8}) {
        compare_decode(k_q4, q4_w13_iq, q4_w13_iq_p, q4_w2_iq, &q4_w2_iq_p,
                       weights::GateUpLayout::split, m, false, false, false);
        compare_decode(k_q4, q4_w13_q4k, q4_w13_q4k_p, q4_w2_q4k, &q4_w2_q4k_p,
                       weights::GateUpLayout::split, m, false, false, false);
    }
    compare_decode(k_q4, q4_w13_iq, q4_w13_iq_p, q4_w2_q4k, &q4_w2_q4k_p,
                   weights::GateUpLayout::interleaved, 1, false, false, true);
    compare_decode(k_q4, q4_w13_q4k, q4_w13_q4k_p, q4_w2_iq, &q4_w2_iq_p,
                   weights::GateUpLayout::interleaved, 4, true, true, false);

    for (int tokens : {9, 64, 200}) {
        compare_prefill(k_q4, q4_w13_iq, q4_w13_iq_p, q4_w2_iq, q4_w2_iq_p,
                        weights::GateUpLayout::split, tokens, false);
        compare_prefill(k_q4, q4_w13_q4k, q4_w13_q4k_p, q4_w2_q4k, q4_w2_q4k_p,
                        weights::GateUpLayout::interleaved, tokens, false);
    }
    compare_prefill(k_q4, q4_w13_iq, q4_w13_iq_p, q4_w2_q4k, q4_w2_q4k_p,
                    weights::GateUpLayout::split, 19, true);
    compare_prefill(k_q4, q4_w13_q4k, q4_w13_q4k_p, q4_w2_iq, q4_w2_iq_p,
                    weights::GateUpLayout::interleaved, 19, true);

    {
        const moe::Shape ink_sh{k_h, k_i, k_e_total, k_topk, true};
        const ExpertMatrix ink_w13 =
            make_expert_matrix(rng, 2 * k_i, k_h, weights::ExpertFormat::q4_k, 0.03);
        const ExpertMatrix ink_w2 =
            make_expert_matrix(rng, k_h, k_i, weights::ExpertFormat::q8_0, 0.03);
        const DeviceArray<uint8_t> ink_w13_p = repack_and_verify_bit_exact(ink_w13);
        verify_dequant_s8tc(ink_w13, ink_w13_p);
        compare_decode(ink_sh, ink_w13, ink_w13_p, ink_w2, nullptr, weights::GateUpLayout::split, 1,
                       true, false, false);
        compare_decode(ink_sh, ink_w13, ink_w13_p, ink_w2, nullptr, weights::GateUpLayout::split, 4,
                       true, true, false);
    }

    {
        const moe::Shape arb_sh{1024, 512, 16, 2, false};
        const ExpertMatrix arb_w13 =
            make_expert_matrix(rng, 2 * arb_sh.inter, arb_sh.hidden, weights::ExpertFormat::iq4_xs,
                               0.03);
        const ExpertMatrix arb_w2 =
            make_expert_matrix(rng, arb_sh.hidden, arb_sh.inter, weights::ExpertFormat::q4_k, 0.03);
        const DeviceArray<uint8_t> arb_w13_p = repack_and_verify_bit_exact(arb_w13);
        const DeviceArray<uint8_t> arb_w2_p = repack_and_verify_bit_exact(arb_w2);
        compare_decode(arb_sh, arb_w13, arb_w13_p, arb_w2, &arb_w2_p, weights::GateUpLayout::split,
                       1, false, false, false);
        compare_decode(arb_sh, arb_w13, arb_w13_p, arb_w2, &arb_w2_p, weights::GateUpLayout::split,
                       4, false, false, false);
    }

    {
        DeviceArray<uint8_t> tiny(256);
        SEPPIA_TEST_THROWS(
            moe::repack_s8tc_inplace(tiny.get(), 1, 16, 256, weights::ExpertFormat::q5_k, stream);,
            std::runtime_error);
        SEPPIA_TEST_THROWS(
            moe::repack_s8tc_inplace(tiny.get(), 1, 16, 1152, weights::ExpertFormat::q4_k, stream);,
            std::runtime_error);
        SEPPIA_TEST_THROWS(
            moe::repack_s8tc_inplace(tiny.get() + 8, 1, 16, 256, weights::ExpertFormat::iq4_xs,
                                     stream);,
            std::runtime_error);
    }

    return ok;
}

bool test_nvfp4_mma_atom_120a(const GpuContext& ctx) {
#ifndef SEPPIA_HAS_SM120A
    (void)ctx;
    std::printf("SKIP nvfp4_mma_atom_120a: built without sm_120a/sm_120f\n");
    return true;
#else
    if (!ctx.facts.has_block_scaled_mma) {
        std::printf("SKIP nvfp4_mma_atom_120a: GPU cc=%d lacks block_scaled_mma\n",
                    ctx.facts.cc());
        return true;
    }

    auto e2m1_f32 = [](uint8_t nib) noexcept -> float {
        constexpr float k_mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
        const float v = k_mag[nib & 7u];
        return (nib & 8u) ? -v : v;
    };
    constexpr uint8_t k_ue4m3_vals[8] = {0x38u, 0x3Au, 0x3Cu, 0x3Eu, 0x40u, 0x42u, 0x44u, 0x46u};

    {
        const std::vector<float> in_vals = {0.0f, 0.5f, 1.5f, -4.0f, 6.0f, -6.0f, 100.0f, -100.0f};
        const uint32_t want = 0xF7F7E310u;
        DeviceArray<float> d_in(in_vals);
        DeviceArray<uint32_t> d_out(1);
        launch_nvfp4_cvt_probe_120a(d_in.get(), d_out.get(), ctx.stream.get());
        ctx.sync();
        const uint32_t got = d_out.download()[0];
        const bool pass = (got == want);
        std::printf("%s nvfp4_cvt_120a: got=0x%08x want=0x%08x\n", pass ? "PASS" : "FAIL", got,
                    want);
        if (!pass) return false;
    }

    DeviceArray<uint8_t> d_ac(16 * 32), d_as(16 * 4), d_bc(8 * 32), d_bs(8 * 4);
    DeviceArray<float> d_c(16 * 8);
    float max_impulse_err = 0.0f;

    std::vector<uint8_t> ac(16 * 32, 0), as(16 * 4, 0), bc(8 * 32, 0), bs(8 * 4, 0);
    for (int tid_a = 0; tid_a < 2; ++tid_a) {
        for (int tid_b = 0; tid_b < 4; ++tid_b) {
            for (int m = 0; m < 16; ++m) {
                for (int k_blk = 0; k_blk < 4; ++k_blk) {
                    std::fill(ac.begin(), ac.end(), 0u);
                    std::fill(as.begin(), as.end(), 0u);
                    std::fill(bc.begin(), bc.end(), 0u);
                    std::fill(bs.begin(), bs.end(), 0u);

                    const int n_sel = (m + k_blk + tid_a + tid_b) & 7;
                    const uint8_t a_code = static_cast<uint8_t>(((m * 3 + k_blk + 1) % 7) + 1);
                    const uint8_t b_code =
                        static_cast<uint8_t>((((n_sel * 5 + k_blk + 1) % 7) + 1) |
                                             (((m ^ n_sel) & 1) ? 8u : 0u));
                    const uint8_t a_sc = k_ue4m3_vals[(m + k_blk) & 7];
                    const uint8_t b_sc = k_ue4m3_vals[(n_sel * 3 + k_blk) & 7];

                    const int k_pos = k_blk * 16 + ((m * 3 + n_sel) & 15);
                    const int byte_idx = k_pos >> 1;
                    const uint8_t a_pack =
                        (k_pos & 1) ? static_cast<uint8_t>(a_code << 4) : a_code;
                    const uint8_t b_pack =
                        (k_pos & 1) ? static_cast<uint8_t>(b_code << 4) : b_code;
                    ac[static_cast<std::size_t>(m) * 32 + byte_idx] = a_pack;
                    bc[static_cast<std::size_t>(n_sel) * 32 + byte_idx] = b_pack;
                    as[static_cast<std::size_t>(m) * 4 + k_blk] = a_sc;
                    bs[static_cast<std::size_t>(n_sel) * 4 + k_blk] = b_sc;

                    d_ac.upload(ac);
                    d_as.upload(as);
                    d_bc.upload(bc);
                    d_bs.upload(bs);
                    launch_nvfp4_mma_probe_120a(tid_a, tid_b, d_ac.get(), d_as.get(), d_bc.get(),
                                                d_bs.get(), d_c.get(), ctx.stream.get());
                    ctx.sync();
                    const auto got = d_c.download();
                    const float expected = e2m1_f32(a_code) * fp8_e4m3_to_f32(a_sc) *
                                           e2m1_f32(b_code) * fp8_e4m3_to_f32(b_sc);
                    for (int rm = 0; rm < 16; ++rm) {
                        for (int rn = 0; rn < 8; ++rn) {
                            const float want = (rm == m && rn == n_sel) ? expected : 0.0f;
                            max_impulse_err = std::max(
                                max_impulse_err,
                                std::fabs(got[static_cast<std::size_t>(rm) * 8 + rn] - want));
                        }
                    }
                }
            }
        }
    }

    Rng rng(1204);
    float max_dense_err = 0.0f;
    for (int tid_a = 0; tid_a < 2; ++tid_a) {
        for (int tid_b = 0; tid_b < 4; ++tid_b) {
            for (uint8_t& c : ac) c = static_cast<uint8_t>(rng.next());
            for (uint8_t& c : bc) c = static_cast<uint8_t>(rng.next());
            for (uint8_t& s : as) s = k_ue4m3_vals[rng.next() & 7];
            for (uint8_t& s : bs) s = k_ue4m3_vals[rng.next() & 7];
            d_ac.upload(ac);
            d_as.upload(as);
            d_bc.upload(bc);
            d_bs.upload(bs);
            launch_nvfp4_mma_probe_120a(tid_a, tid_b, d_ac.get(), d_as.get(), d_bc.get(),
                                        d_bs.get(), d_c.get(), ctx.stream.get());
            ctx.sync();
            const auto got = d_c.download();
            for (int m = 0; m < 16; ++m) {
                for (int n = 0; n < 8; ++n) {
                    float ref = 0.0f;
                    for (int kb = 0; kb < 4; ++kb) {
                        float blk_dot = 0.0f;
                        for (int j = 0; j < 16; ++j) {
                            const int k = kb * 16 + j;
                            const uint8_t ab = ac[static_cast<std::size_t>(m) * 32 + (k >> 1)];
                            const uint8_t bb = bc[static_cast<std::size_t>(n) * 32 + (k >> 1)];
                            const uint8_t an = (k & 1) ? (ab >> 4) : (ab & 0xFu);
                            const uint8_t bn = (k & 1) ? (bb >> 4) : (bb & 0xFu);
                            blk_dot += e2m1_f32(an) * e2m1_f32(bn);
                        }
                        ref += blk_dot * fp8_e4m3_to_f32(as[static_cast<std::size_t>(m) * 4 + kb]) *
                               fp8_e4m3_to_f32(bs[static_cast<std::size_t>(n) * 4 + kb]);
                    }
                    max_dense_err = std::max(
                        max_dense_err, std::fabs(got[static_cast<std::size_t>(m) * 8 + n] - ref));
                }
            }
        }
    }

    const bool pass = (max_impulse_err == 0.0f && max_dense_err == 0.0f);
    std::printf("%s nvfp4_mma_atom_120a: impulse_err=%.1f dense_err=%.1f (exact 0.0f)\n",
                pass ? "PASS" : "FAIL", max_impulse_err, max_dense_err);
    return pass;
#endif
}

bool test_quantize_nvfp4_120a(const GpuContext& ctx, Rng& rng) {
    const moe::LaunchPolicy pol = nn::moe_policy(ctx.facts, ctx.paths);
    if (!moe::wgemm_nvfp4_supported(weights::ExpertFormat::nvfp4,
                                    weights::GateUpLayout::interleaved, true, pol,
                                    nn::moe_shape(ModelConfig::qwen4_35b_a3b()))) {
        return true;
    }

    bool ok = true;
    {
        moe::quantize_nvfp4(nullptr, 0, 16, nullptr, nullptr, nullptr, ctx.stream.get());
        DeviceArray<uint16_t> tiny_x(32);
        DeviceArray<uint8_t> tiny_c(32), tiny_s(16);
        DeviceArray<float> tiny_f(4);
        SEPPIA_TEST_THROWS(
            moe::quantize_nvfp4(tiny_x.get(), 1, 24, tiny_c.get(), tiny_s.get(), tiny_f.get(),
                                ctx.stream.get());,
            std::runtime_error);
        SEPPIA_TEST_THROWS(
            moe::quantize_nvfp4(tiny_x.get() + 1, 1, 16, tiny_c.get(), tiny_s.get(), tiny_f.get(),
                                ctx.stream.get());,
            std::runtime_error);
        SEPPIA_TEST_THROWS(
            moe::quantize_nvfp4(tiny_x.get(), 1, 16, tiny_c.get() + 4, tiny_s.get(), tiny_f.get(),
                                ctx.stream.get());,
            std::runtime_error);
    }
    for (int cols : {16, 512, 1152, 1536, 2048, 2304, 4096, 8192, 9216}) {
        const int rows = 12;
        std::vector<float> x = randn_bf16(rng, static_cast<std::size_t>(rows) * cols, 1.0);
        x[static_cast<std::size_t>(1) * cols + 7] = 1024.0f;
        for (int c = 0; c < cols; ++c) x[static_cast<std::size_t>(2) * cols + c] = 0.0f;
        for (int c = 0; c < cols; ++c) x[static_cast<std::size_t>(3) * cols + c] = 1e-37f;
        x[static_cast<std::size_t>(4) * cols + 0] = std::numeric_limits<float>::quiet_NaN();
        x[static_cast<std::size_t>(4) * cols + 1] = std::numeric_limits<float>::infinity();
        x[static_cast<std::size_t>(4) * cols + 2] = -std::numeric_limits<float>::infinity();
        for (int c = 0; c < cols; ++c) {
            x[static_cast<std::size_t>(5) * cols + c] =
                (c & 1) ? std::numeric_limits<float>::quiet_NaN()
                        : std::numeric_limits<float>::infinity();
        }
        if (cols >= 32) {
            for (int c = 0; c < cols; ++c) x[static_cast<std::size_t>(7) * cols + c] = 0.0f;
            x[static_cast<std::size_t>(7) * cols + 0] = 1.1754944e-38f;
            x[static_cast<std::size_t>(7) * cols + 16] = 1e-34f;
        }

        std::vector<uint16_t> x_bf(x.size());
        for (std::size_t i = 0; i < x.size(); ++i) {
            if (std::isnan(x[i])) {
                x_bf[i] = 0x7FC0u;
            } else if (std::isinf(x[i])) {
                x_bf[i] = x[i] > 0.0f ? 0x7F80u : 0xFF80u;
            } else {
                x_bf[i] = f32_to_bf16(x[i]);
            }
        }

        DeviceArray<uint16_t> d_x(x_bf);
        DeviceArray<uint8_t> d_codes(static_cast<std::size_t>(rows) * (cols / 2));
        DeviceArray<uint8_t> d_scales(static_cast<std::size_t>(rows) * (cols / 16));
        DeviceArray<float> d_factors(static_cast<std::size_t>(rows));
        moe::quantize_nvfp4(d_x.get(), rows, cols, d_codes.get(), d_scales.get(), d_factors.get(),
                            ctx.stream.get());
        ctx.sync();

        const auto codes = d_codes.download();
        const auto scales = d_scales.download();
        const auto factors = d_factors.download();

        int bad_scales = 0;
        for (uint8_t s : scales) {
            if (s == 0x7Fu || (s & 0x80u) != 0u) ++bad_scales;
        }
        int bad_factors = 0;
        for (float f : factors) {
            if (!std::isfinite(f) || f < 0.0f) ++bad_factors;
        }
        bool special_ok = (factors[2] == 0.0f && factors[3] == 0.0f && factors[5] == 0.0f &&
                           factors[4] > 0.0f && std::isfinite(factors[4]));
        if (cols >= 32) {
            special_ok &= (factors[7] > 0.0f && std::isfinite(factors[7]));
            for (int b = 0; b < 8; ++b) {
                special_ok &= (codes[static_cast<std::size_t>(7) * (cols / 2) + b] == 0u);
            }
        }

        std::vector<float> deq(static_cast<std::size_t>(cols));
        double max_rel = 0.0;
        for (int r : {0, 1, 6, 11}) {
            model::dequant_nvfp4_native_row_f32(
                &codes[static_cast<std::size_t>(r) * (cols / 2)],
                &scales[static_cast<std::size_t>(r) * (cols / 16)], cols, deq.data(), factors[r]);
            std::vector<double> ref(static_cast<std::size_t>(cols));
            for (int c = 0; c < cols; ++c) ref[c] = x[static_cast<std::size_t>(r) * cols + c];
            max_rel = std::max(max_rel, rel_l2(deq, ref));
        }

        const bool pass =
            (bad_scales == 0 && bad_factors == 0 && special_ok && max_rel < 0.14);
        std::printf("%s quantize_nvfp4 cols=%d: bad_sc=%d bad_f=%d special=%d rel_l2=%.4f\n",
                    pass ? "PASS" : "FAIL", cols, bad_scales, bad_factors, special_ok ? 1 : 0,
                    max_rel);
        ok &= pass;
    }
    return ok;
}

bool test_prefill_moe_nvfp4_120a(const GpuContext& ctx, Rng& rng) {
    const moe::LaunchPolicy pol = nn::moe_policy(ctx.facts, ctx.paths);
    constexpr moe::Shape k_q4 = nn::moe_shape(ModelConfig::qwen4_35b_a3b());
    constexpr moe::Shape k_i2{};
    constexpr moe::Shape k_gen{.hidden = 1536, .inter = 512, .experts = 64, .top_k = 4, .softcap_act = false};

    if (!moe::wgemm_nvfp4_supported(weights::ExpertFormat::nvfp4,
                                    weights::GateUpLayout::interleaved, true, pol, k_q4)) {
        SEPPIA_TEST_CHECK(!moe::wgemm_nvfp4_supported(weights::ExpertFormat::nvfp4,
                                                      weights::GateUpLayout::interleaved, false,
                                                      pol, k_q4));
        std::printf("PASS wgemm_nvfp4_120a fallback check (cc=%d, block_scaled_mma=%d)\n",
                    ctx.facts.cc(), pol.block_scaled_mma ? 1 : 0);
        return true;
    }

    bool ok = true;
    {
        weights::Expert empty_ex{};
        moe::RouteWork empty_rw{};
        moe::wgemm_gate_up_nvfp4(empty_ex, nullptr, nullptr, nullptr, 0, empty_rw, nullptr, pol,
                                 ctx.stream.get());
        moe::wgemm_down_nvfp4(empty_ex, nullptr, nullptr, nullptr, 0, empty_rw, nullptr, pol,
                              ctx.stream.get());
    }
    auto run_shape = [&](const char* label, const moe::Shape& sh,
                         std::initializer_list<int> tok_list) {
        const ExpertMatrix w13 =
            make_expert_matrix(rng, 2 * sh.inter, sh.hidden, weights::ExpertFormat::nvfp4, 0.03);
        const ExpertMatrix w2 =
            make_expert_matrix(rng, sh.hidden, sh.inter, weights::ExpertFormat::nvfp4, 0.03);
        const weights::Expert ex = make_expert_desc(w13, w2, weights::GateUpLayout::interleaved);
        const auto w13_codes = w13.codes->download();
        const auto w13_scales = w13.scales->download();
        const auto w13_factor = w13.factor->download();
        const auto w2_codes = w2.codes->download();
        const auto w2_scales = w2.scales->download();
        const auto w2_factor = w2.factor->download();

        for (int tokens : tok_list) {
            std::vector<float> logits(static_cast<std::size_t>(tokens) * sh.experts);
            for (float& v : logits) v = static_cast<float>(rng.normal() * 2.0);
            for (int t = 0; t < tokens; ++t) {
                for (int e = k_e_alloc; e < sh.experts; ++e) {
                    logits[static_cast<std::size_t>(t) * sh.experts + e] = -1e30f;
                }
            }
            const std::vector<float> x =
                randn_bf16(rng, static_cast<std::size_t>(tokens) * sh.hidden, 1.0);

            DeviceArray<float> d_logits(logits),
                d_wts(static_cast<std::size_t>(tokens) * sh.top_k);
            DeviceArray<int32_t> d_idx(static_cast<std::size_t>(tokens) * sh.top_k),
                d_counts(sh.experts);
            DeviceArray<uint16_t> d_x(to_bf16(x)),
                d_act(static_cast<std::size_t>(tokens) * sh.top_k * sh.inter),
                d_down(static_cast<std::size_t>(tokens) * sh.top_k * sh.hidden);
            DeviceArray<uint8_t> d_xc(static_cast<std::size_t>(tokens) * (sh.hidden / 2)),
                d_xs(static_cast<std::size_t>(tokens) * (sh.hidden / 16));
            DeviceArray<float> d_xf(static_cast<std::size_t>(tokens));
            DeviceArray<uint8_t> d_ac(static_cast<std::size_t>(tokens) * sh.top_k * (sh.inter / 2)),
                d_as(static_cast<std::size_t>(tokens) * sh.top_k * (sh.inter / 16));
            DeviceArray<float> d_af(static_cast<std::size_t>(tokens) * sh.top_k);

            const moe::WorkspaceBytes wb = moe::workspace_bytes(pol, 8, tokens, sh);
            DeviceArray<uint8_t> scratch(wb.scratch_bytes);
            DeviceArray<uint32_t> counters(std::max<std::size_t>(wb.counter_bytes / sizeof(uint32_t), 64));
            moe::Workspace ws{scratch.get(), scratch.bytes(), counters.get(), counters.bytes()};
            const moe::RouteWork work = moe::bind_route_work(ws, tokens, sh);

            moe::topk(d_logits.get(), nullptr, tokens, d_idx.get(), d_wts.get(), d_counts.get(),
                      ctx.stream.get(), sh, !sh.softcap_act);
            moe::route(d_idx.get(), tokens, work, ctx.stream.get());
            moe::quantize_nvfp4(d_x.get(), tokens, sh.hidden, d_xc.get(), d_xs.get(), d_xf.get(),
                                ctx.stream.get());
            moe::wgemm_gate_up_nvfp4(ex, d_xc.get(), d_xs.get(), d_xf.get(), tokens, work,
                                     d_act.get(), pol, ctx.stream.get());
            moe::quantize_nvfp4(d_act.get(), tokens * sh.top_k, sh.inter, d_ac.get(), d_as.get(),
                                d_af.get(), ctx.stream.get());
            moe::wgemm_down_nvfp4(ex, d_ac.get(), d_as.get(), d_af.get(), tokens, work,
                                  d_down.get(), pol, ctx.stream.get());
            ctx.sync();

            const auto idx = d_idx.download();
            const auto xc = d_xc.download();
            const auto xs = d_xs.download();
            const auto xf = d_xf.download();
            const auto ac = d_ac.download();
            const auto as = d_as.download();
            const auto af = d_af.download();
            const auto act_g = bf16_download(d_act);
            const auto down_g = bf16_download(d_down);

            std::vector<int32_t> pdst(static_cast<std::size_t>(tokens) * sh.top_k);
            CUDA_CHECK(cudaMemcpy(pdst.data(), work.pair_dst, pdst.size() * sizeof(int32_t),
                                  cudaMemcpyDeviceToHost));
            std::vector<int> pos_of(static_cast<std::size_t>(tokens) * sh.top_k);
            for (int pp = 0; pp < tokens * sh.top_k; ++pp) pos_of[pdst[pp]] = pp;

            std::vector<float> got_a, got_d, xq_row(sh.hidden), aq_row(sh.inter);
            std::vector<float> grow(sh.hidden), urow(sh.hidden), drow(sh.inter);
            std::vector<double> ref_a, ref_d;
            const int t_step = std::max(1, tokens / 8);
            const int i_step = std::max(1, sh.inter / 16);
            const int n_step = std::max(1, sh.hidden / 16);
            for (int t = 0; t < tokens; t += t_step) {
                model::dequant_nvfp4_native_row_f32(
                    &xc[static_cast<std::size_t>(t) * (sh.hidden / 2)],
                    &xs[static_cast<std::size_t>(t) * (sh.hidden / 16)], sh.hidden, xq_row.data(),
                    xf[t]);
                for (int k = 0; k < sh.top_k; ++k) {
                    const int dst = t * sh.top_k + k;
                    const int e = idx[dst];
                    const int pp = pos_of[dst];
                    for (int i = 0; i < sh.inter; i += i_step) {
                        const std::size_t gr = static_cast<std::size_t>(e) * 2 * sh.inter + 2 * i;
                        const std::size_t ur = gr + 1;
                        model::dequant_nvfp4_native_row_f32(
                            &w13_codes[gr * (sh.hidden / 2)], &w13_scales[gr * (sh.hidden / 16)],
                            sh.hidden, grow.data(), w13_factor[e]);
                        model::dequant_nvfp4_native_row_f32(
                            &w13_codes[ur * (sh.hidden / 2)], &w13_scales[ur * (sh.hidden / 16)],
                            sh.hidden, urow.data(), w13_factor[e]);
                        double g = 0.0, u = 0.0;
                        for (int c = 0; c < sh.hidden; ++c) {
                            g += static_cast<double>(grow[c]) * xq_row[c];
                            u += static_cast<double>(urow[c]) * xq_row[c];
                        }
                        const double act_v = sh.softcap_act
                                                 ? swiglu_ref(g, u)
                                                 : (g / (1.0 + std::exp(-g))) * u;
                        ref_a.push_back(act_v);
                        got_a.push_back(act_g[static_cast<std::size_t>(pp) * sh.inter + i]);
                    }
                    model::dequant_nvfp4_native_row_f32(
                        &ac[static_cast<std::size_t>(pp) * (sh.inter / 2)],
                        &as[static_cast<std::size_t>(pp) * (sh.inter / 16)], sh.inter,
                        aq_row.data(), af[pp]);
                    for (int n = 0; n < sh.hidden; n += n_step) {
                        const std::size_t dr = static_cast<std::size_t>(e) * sh.hidden + n;
                        model::dequant_nvfp4_native_row_f32(
                            &w2_codes[dr * (sh.inter / 2)], &w2_scales[dr * (sh.inter / 16)],
                            sh.inter, drow.data(), w2_factor[e]);
                        double acc = 0.0;
                        for (int c = 0; c < sh.inter; ++c) {
                            acc += static_cast<double>(drow[c]) * aq_row[c];
                        }
                        ref_d.push_back(acc);
                        got_d.push_back(down_g[static_cast<std::size_t>(dst) * sh.hidden + n]);
                    }
                }
            }
            const double rms_a = rms(ref_a);
            const double rms_d = rms(ref_d);
            char what[96];
            std::snprintf(what, sizeof(what), "wgemm_gate_up_nvfp4 %s T=%d", label, tokens);
            ok &= OracleCheck{what, 1.0 / 64.0, 2e-3 + 2e-3 * rms_a, 1.0}(got_a, ref_a);
            std::snprintf(what, sizeof(what), "wgemm_down_nvfp4 %s T=%d", label, tokens);
            ok &= OracleCheck{what, 1.0 / 64.0, 1e-3 + 2e-3 * rms_d, 1.0}(got_d, ref_d);
        }
    };

    run_shape("qwen4", k_q4, {9, 16, 17, 31, 32, 33, 64, 127, 128, 129, 256, 512, 513, 1024, 4096});
    run_shape("inkling2", k_i2, {17, 64, 513, 1024});
    run_shape("generic", k_gen, {33, 129, 513});

    {
        const ExpertMatrix w13 =
            make_expert_matrix(rng, 2 * k_q4.inter, k_q4.hidden, weights::ExpertFormat::nvfp4, 0.03);
        const ExpertMatrix w2 =
            make_expert_matrix(rng, k_q4.hidden, k_q4.inter, weights::ExpertFormat::nvfp4, 0.03);
        nn::MoE moe_layer{};
        moe_layer.experts = make_expert_desc(w13, w2, weights::GateUpLayout::interleaved);
        moe_layer.facts = &ctx.facts;
        moe_layer.paths = &ctx.paths;
        moe_layer.shape = k_q4;

        gpu::Paths fp8_paths = ctx.paths;
        fp8_paths.moe_mma = gpu::MoeMmaPath::bf16_dequant;
        nn::MoE moe_fp8 = moe_layer;
        moe_fp8.paths = &fp8_paths;

        const int measure_tok = 600;
        const float dummy_logit = 0.0f;
        nn::Ctx m_nv = nn::Ctx::measure();
        moe_layer.prefill(m_nv, nn::Tensor<const __nv_bfloat16>{nullptr, measure_tok, k_q4.hidden},
                          &dummy_logit,
                          nn::Tensor<__nv_bfloat16>{nullptr, measure_tok, k_q4.hidden}, {}, nullptr,
                          true);
        nn::Ctx m_fp8 = nn::Ctx::measure();
        moe_fp8.prefill(m_fp8, nn::Tensor<const __nv_bfloat16>{nullptr, measure_tok, k_q4.hidden},
                        &dummy_logit,
                        nn::Tensor<__nv_bfloat16>{nullptr, measure_tok, k_q4.hidden}, {}, nullptr,
                        true);
        const bool scratch_ok = m_nv.total_bytes() < m_fp8.total_bytes();
        std::printf("%s nn::MoE::prefill nvfp4 scratch: nvfp4=%zu B < fp8=%zu B\n",
                    scratch_ok ? "PASS" : "FAIL", m_nv.total_bytes(), m_fp8.total_bytes());
        ok &= scratch_ok;

        moe::ExpertLora dummy_lora{};
        dummy_lora.n_w1 = 1;
        dummy_lora.w1[0].rank = 16;
        nn::MoE moe_nv_lora = moe_layer;
        moe_nv_lora.lora = &dummy_lora;
        nn::MoE moe_fp8_lora = moe_fp8;
        moe_fp8_lora.lora = &dummy_lora;
        nn::Ctx m_nv_lora = nn::Ctx::measure();
        moe_nv_lora.prefill(m_nv_lora,
                            nn::Tensor<const __nv_bfloat16>{nullptr, measure_tok, k_q4.hidden},
                            &dummy_logit,
                            nn::Tensor<__nv_bfloat16>{nullptr, measure_tok, k_q4.hidden}, {},
                            nullptr, true);
        nn::Ctx m_fp8_lora = nn::Ctx::measure();
        moe_fp8_lora.prefill(m_fp8_lora,
                             nn::Tensor<const __nv_bfloat16>{nullptr, measure_tok, k_q4.hidden},
                             &dummy_logit,
                             nn::Tensor<__nv_bfloat16>{nullptr, measure_tok, k_q4.hidden}, {},
                             nullptr, true);
        const bool lora_measure_ok = m_nv_lora.total_bytes() == m_fp8_lora.total_bytes();
        std::printf("%s nn::MoE::prefill lora measure: nv_lora=%zu B == fp8_lora=%zu B\n",
                    lora_measure_ok ? "PASS" : "FAIL", m_nv_lora.total_bytes(),
                    m_fp8_lora.total_bytes());
        ok &= lora_measure_ok;

        DeviceArray<uint8_t> scratch_buf(m_nv.total_bytes());
        DeviceArray<uint8_t> scratch_ref(m_fp8.total_bytes());
        for (int tokens : {8, 64}) {
            std::vector<float> logits(static_cast<std::size_t>(tokens) * k_q4.experts, -1e30f);
            for (int t = 0; t < tokens; ++t) {
                for (int e = 0; e < k_e_alloc; ++e) {
                    logits[static_cast<std::size_t>(t) * k_q4.experts + e] =
                        static_cast<float>(rng.normal() * 2.0);
                }
            }
            const std::vector<float> x =
                randn_bf16(rng, static_cast<std::size_t>(tokens) * k_q4.hidden, 1.0);
            DeviceArray<float> d_logits(logits);
            DeviceArray<uint16_t> d_x(to_bf16(x));
            DeviceArray<uint16_t> d_out_nv(static_cast<std::size_t>(tokens) * k_q4.hidden);
            DeviceArray<uint16_t> d_out_ref(static_cast<std::size_t>(tokens) * k_q4.hidden);

            nn::Ctx c_nv = nn::Ctx::over(scratch_buf.get(), scratch_buf.bytes(), ctx.stream.get());
            moe_layer.prefill(
                c_nv,
                nn::Tensor<const __nv_bfloat16>{
                    reinterpret_cast<const __nv_bfloat16*>(d_x.get()), tokens, k_q4.hidden},
                d_logits.get(),
                nn::Tensor<__nv_bfloat16>{reinterpret_cast<__nv_bfloat16*>(d_out_nv.get()), tokens,
                                          k_q4.hidden},
                {}, nullptr, true);

            nn::Ctx c_ref =
                nn::Ctx::over(scratch_ref.get(), scratch_ref.bytes(), ctx.stream.get());
            moe_fp8.prefill(
                c_ref,
                nn::Tensor<const __nv_bfloat16>{
                    reinterpret_cast<const __nv_bfloat16*>(d_x.get()), tokens, k_q4.hidden},
                d_logits.get(),
                nn::Tensor<__nv_bfloat16>{reinterpret_cast<__nv_bfloat16*>(d_out_ref.get()),
                                          tokens, k_q4.hidden},
                {}, nullptr, true);
            ctx.sync();

            const auto got_nv = bf16_download(d_out_nv);
            if (tokens <= 8) {
                DeviceArray<int32_t> d_idx(static_cast<std::size_t>(tokens) * k_q4.top_k),
                    d_cnt(k_q4.experts);
                DeviceArray<float> d_wts(static_cast<std::size_t>(tokens) * k_q4.top_k);
                DeviceArray<uint16_t> d_act(static_cast<std::size_t>(tokens) * k_q4.top_k *
                                            k_q4.inter),
                    d_dn(static_cast<std::size_t>(tokens) * k_q4.top_k * k_q4.hidden),
                    d_bf_out(static_cast<std::size_t>(tokens) * k_q4.hidden);
                const moe::WorkspaceBytes wb = moe::workspace_bytes(pol, 8, tokens, k_q4);
                DeviceArray<uint8_t> rscr(wb.scratch_bytes);
                moe::Workspace rws{rscr.get(), rscr.bytes(), nullptr, 0};
                const moe::RouteWork rwork = moe::bind_route_work(rws, tokens, k_q4);
                moe::topk(d_logits.get(), nullptr, tokens, d_idx.get(), d_wts.get(), d_cnt.get(),
                          ctx.stream.get(), k_q4, true);
                moe::route(d_idx.get(), tokens, rwork, ctx.stream.get());
                moe::wgemm_gate_up(moe_layer.experts, d_x.get(), tokens, rwork, d_act.get(), pol,
                                   ctx.stream.get());
                moe::wgemm_down(moe_layer.experts, d_act.get(), tokens, rwork, d_dn.get(), pol,
                                ctx.stream.get());
                moe::combine(d_dn.get(), d_wts.get(), tokens, d_bf_out.get(), ctx.stream.get(),
                             k_q4);
                ctx.sync();
                const auto got_bf = bf16_download(d_bf_out);
                std::vector<double> ref_d(got_bf.begin(), got_bf.end());
                const double l2 = rel_l2(got_nv, ref_d);
                const bool pass = std::isfinite(l2) && l2 == 0.0;
                std::printf("%s nn::MoE::prefill end-to-end T=%d (W4A16 exact): rel_l2=%.6f\n",
                            pass ? "PASS" : "FAIL", tokens, l2);
                ok &= pass;
            } else {
                const auto got_ref = bf16_download(d_out_ref);
                std::vector<double> ref_d(got_ref.begin(), got_ref.end());
                const double l2 = rel_l2(got_nv, ref_d);
                const bool pass = std::isfinite(l2) && l2 < 0.22;
                std::printf("%s nn::MoE::prefill end-to-end T=%d (W4A4 vs W4A8): rel_l2=%.5f\n",
                            pass ? "PASS" : "FAIL", tokens, l2);
                ok &= pass;
            }
        }
    }

    return ok;
}

}  // namespace

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("kernels_moe_experts", [] {
        GpuContext ctx;
        if (const char* env = std::getenv("SEPPIA_MOE_PREFILL_BENCH");
            env != nullptr && env[0] != '\0' && std::strcmp(env, "0") != 0) {
            run_prefill_wgemm_bench(ctx);
            return;
        }
        if (const char* env = std::getenv("SEPPIA_MOE_BENCH");
            env != nullptr && env[0] != '\0' && std::strcmp(env, "0") != 0) {
            run_moe_bench(ctx);
            return;
        }
        auto run_nvfp4_suite = [&]() {
            Rng nv_rng(20261215);
            bool nv_ok = true;
            nv_ok &= test_nvfp4_mma_atom_120a(ctx);
            nv_ok &= test_quantize_nvfp4_120a(ctx, nv_rng);
            nv_ok &= test_prefill_moe_nvfp4_120a(ctx, nv_rng);
            return nv_ok;
        };
        if (const char* env = std::getenv("SEPPIA_MOE_NVFP4_ONLY");
            env != nullptr && env[0] != '\0' && std::strcmp(env, "0") != 0) {
            SEPPIA_TEST_CHECK(run_nvfp4_suite());
            return;
        }
        Rng rng(1152);
        bool ok = run_nvfp4_suite();

        const ExpertMatrix w13_nv = make_expert_matrix(rng, 2 * k_i, k_h, weights::ExpertFormat::nvfp4, 0.03);
        const ExpertMatrix w2_nv = make_expert_matrix(rng, k_h, k_i, weights::ExpertFormat::nvfp4, 0.03);
        const ExpertMatrix w13_mx = make_expert_matrix(rng, 2 * k_i, k_h, weights::ExpertFormat::mxfp8, 0.03);
        const ExpertMatrix w2_mx = make_expert_matrix(rng, k_h, k_i, weights::ExpertFormat::mxfp8, 0.03);
        const ExpertMatrix w13_bf = make_expert_matrix(rng, 2 * k_i, k_h, weights::ExpertFormat::bf16, 0.03);
        const ExpertMatrix w2_bf = make_expert_matrix(rng, k_h, k_i, weights::ExpertFormat::bf16, 0.03);
        const ExpertMatrix w13_q4k = make_expert_matrix(rng, 2 * k_i, k_h, weights::ExpertFormat::q4_k, 0.03);
        const ExpertMatrix w2_q80 = make_expert_matrix(rng, k_h, k_i, weights::ExpertFormat::q8_0, 0.03);

        ok &= test_dequant(ctx, w13_nv);
        ok &= test_dequant(ctx, w2_nv);
        ok &= test_dequant(ctx, w13_mx);
        ok &= test_dequant(ctx, w2_mx);

        for (int m : {1, 3, 4, 8}) {
            ok &= test_decode_up_down(ctx, rng, w13_nv, w2_nv, weights::GateUpLayout::interleaved, m,
                                      gpu::MoeDownPath::split_k);
            ok &= test_decode_up_down(ctx, rng, w13_mx, w2_mx, weights::GateUpLayout::interleaved, m,
                                      gpu::MoeDownPath::fused_persistent);
        }
        {
            Rng rng_spec(20261211);
            for (int sms : {82, 128, 188}) {
                ok &= test_decode_up_down(ctx, rng_spec, w13_nv, w2_nv,
                                          weights::GateUpLayout::interleaved, 1,
                                          gpu::MoeDownPath::split_k, sms);
                ok &= test_decode_up_down(ctx, rng_spec, w13_mx, w2_mx,
                                          weights::GateUpLayout::interleaved, 1,
                                          gpu::MoeDownPath::fused_persistent, sms);
                ok &= test_decode_up_down(ctx, rng_spec, w13_mx, w2_mx,
                                          weights::GateUpLayout::interleaved, 2,
                                          gpu::MoeDownPath::fused_persistent, sms);
            }
            for (int m : {2, 6}) {
                ok &= test_decode_up_down(ctx, rng_spec, w13_nv, w2_nv,
                                          weights::GateUpLayout::interleaved, m,
                                          gpu::MoeDownPath::split_k);
                ok &= test_decode_up_down(ctx, rng_spec, w13_mx, w2_mx,
                                          weights::GateUpLayout::interleaved, m,
                                          gpu::MoeDownPath::fused_persistent);
            }
            if (ctx.facts.has_block_scaled_mma) {
                Rng rng_odr(20261215);
                ok &= test_decode_up_down(ctx, rng_odr, w13_nv, w2_nv,
                                          weights::GateUpLayout::interleaved, 3,
                                          gpu::MoeDownPath::split_k, 0,
                                          gpu::MoeMmaPath::block_scaled_120a);
                ok &= test_decode_up_down(ctx, rng_odr, w13_nv, w2_nv,
                                          weights::GateUpLayout::interleaved, 3,
                                          gpu::MoeDownPath::split_k, 0,
                                          gpu::MoeMmaPath::bf16_dequant);
            }
        }
        {
            constexpr moe::Shape k_q4 = nn::moe_shape(ModelConfig::qwen4_35b_a3b());
            const ExpertMatrix q4_w13_iq4xs =
                make_expert_matrix(rng, 2 * k_q4.inter, k_q4.hidden, weights::ExpertFormat::iq4_xs, 0.03);
            const ExpertMatrix q4_w2_q4k =
                make_expert_matrix(rng, k_q4.hidden, k_q4.inter, weights::ExpertFormat::q4_k, 0.03);
            const ExpertMatrix q4_w13_q4k =
                make_expert_matrix(rng, 2 * k_q4.inter, k_q4.hidden, weights::ExpertFormat::q4_k, 0.03);
            const ExpertMatrix q4_w2_iq4xs =
                make_expert_matrix(rng, k_q4.hidden, k_q4.inter, weights::ExpertFormat::iq4_xs, 0.03);
            for (int m : {1, 4, 8}) {
                ok &= test_qwen4_decode_up_down(ctx, rng, q4_w13_iq4xs, q4_w2_q4k,
                                                weights::GateUpLayout::split, m);
                ok &= test_qwen4_decode_up_down(ctx, rng, q4_w13_q4k, q4_w2_iq4xs,
                                                weights::GateUpLayout::interleaved, m);
            }
            Rng kq_rng(20261206);
            const ExpertMatrix q4_w13_q5k =
                make_expert_matrix(kq_rng, 2 * k_q4.inter, k_q4.hidden, weights::ExpertFormat::q5_k, 0.03);
            const ExpertMatrix q4_w2_q5k =
                make_expert_matrix(kq_rng, k_q4.hidden, k_q4.inter, weights::ExpertFormat::q5_k, 0.03);
            const ExpertMatrix q4_w13_q6k =
                make_expert_matrix(kq_rng, 2 * k_q4.inter, k_q4.hidden, weights::ExpertFormat::q6_k, 0.03);
            const ExpertMatrix q4_w2_q6k =
                make_expert_matrix(kq_rng, k_q4.hidden, k_q4.inter, weights::ExpertFormat::q6_k, 0.03);
            for (int m : {1, 4, 8}) {
                ok &= test_qwen4_decode_up_down(ctx, kq_rng, q4_w13_q5k, q4_w2_q6k,
                                                weights::GateUpLayout::split, m);
                ok &= test_qwen4_decode_up_down(ctx, kq_rng, q4_w13_q6k, q4_w2_q5k,
                                                weights::GateUpLayout::interleaved, m);
            }
            ok &= test_qwen4_cached_kquant(ctx, kq_rng, q4_w13_q5k, q4_w2_q6k,
                                           weights::GateUpLayout::split);
            ok &= test_qwen4_cached_kquant(ctx, kq_rng, q4_w13_q6k, q4_w2_q5k,
                                           weights::GateUpLayout::interleaved);
            Rng fp8_rng(20261214);
            ok &= test_fp8_block_suite(ctx, fp8_rng);
            Rng nv4_rng(20261216);
            ok &= test_qwen4_nvfp4_suite(ctx, nv4_rng);
            Rng s8tc_rng(20261215);
            ok &= test_moe_s8tc_suite(ctx, s8tc_rng);
        }
        ok &= test_decode_up_down(ctx, rng, w13_bf, w2_bf, weights::GateUpLayout::interleaved, 3,
                                  gpu::MoeDownPath::fused_persistent);
        ok &= test_decode_up_down(ctx, rng, w13_q4k, w2_q80, weights::GateUpLayout::interleaved, 3,
                                  gpu::MoeDownPath::split_k);
        ok &= test_decode_up_down(ctx, rng, w13_q4k, w2_q80, weights::GateUpLayout::split, 3,
                                  gpu::MoeDownPath::fused_persistent);

        ok &= test_prefill_moe(ctx, rng, w13_nv, w2_nv, weights::GateUpLayout::interleaved, 9);
        ok &= test_prefill_moe(ctx, rng, w13_nv, w2_nv, weights::GateUpLayout::interleaved, 200);
        ok &= test_prefill_moe(ctx, rng, w13_nv, w2_nv, weights::GateUpLayout::interleaved, 600);
        ok &= test_prefill_moe(ctx, rng, w13_mx, w2_mx, weights::GateUpLayout::interleaved, 200);
        ok &= test_prefill_moe(ctx, rng, w13_bf, w2_bf, weights::GateUpLayout::interleaved, 64);
        ok &= test_prefill_moe(ctx, rng, w13_q4k, w2_q80, weights::GateUpLayout::interleaved, 64);
        ok &= test_prefill_moe(ctx, rng, w13_q4k, w2_q80, weights::GateUpLayout::split, 64);
        ok &= test_prefill_moe(ctx, rng, w13_nv, w2_nv, weights::GateUpLayout::interleaved, 400);
        ok &= test_prefill_moe(ctx, rng, w13_mx, w2_mx, weights::GateUpLayout::interleaved, 400);

        for (int tokens : {9, 200, 600}) {
            ok &= test_prefill_moe_quant(ctx, rng, w13_nv, w2_nv, tokens, PrefillQuant::fp8);
        }
        for (int tokens : {200, 600}) {
            ok &= test_prefill_moe_quant(ctx, rng, w13_mx, w2_mx, tokens, PrefillQuant::fp8);
        }
        for (int tokens : {9, 200, 600}) {
            ok &= test_prefill_moe_quant(ctx, rng, w13_nv, w2_nv, tokens, PrefillQuant::int8);
        }
        for (int tokens : {9, 200, 600}) {
            ok &= test_prefill_moe_quant(ctx, rng, w13_mx, w2_mx, tokens, PrefillQuant::int8);
        }

        {
            Rng q8_rng(20261204);
            constexpr moe::Shape k_q4 = nn::moe_shape(ModelConfig::qwen4_35b_a3b());
            const ExpertMatrix q4_w13_iq4xs =
                make_expert_matrix(q8_rng, 2 * k_q4.inter, k_q4.hidden, weights::ExpertFormat::iq4_xs, 0.03);
            const ExpertMatrix q4_w2_q4k =
                make_expert_matrix(q8_rng, k_q4.hidden, k_q4.inter, weights::ExpertFormat::q4_k, 0.03);
            const ExpertMatrix q4_w13_q4k =
                make_expert_matrix(q8_rng, 2 * k_q4.inter, k_q4.hidden, weights::ExpertFormat::q4_k, 0.03);
            const ExpertMatrix q4_w2_iq4xs =
                make_expert_matrix(q8_rng, k_q4.hidden, k_q4.inter, weights::ExpertFormat::iq4_xs, 0.03);
            for (int tokens : {9, 200, 600}) {
                ok &= test_prefill_moe_q8(ctx, q8_rng, q4_w13_iq4xs, q4_w2_q4k,
                                          weights::GateUpLayout::split, tokens);
            }
            for (int tokens : {64, 200}) {
                ok &= test_prefill_moe_q8(ctx, q8_rng, q4_w13_q4k, q4_w2_iq4xs,
                                          weights::GateUpLayout::interleaved, tokens);
            }
            const ExpertMatrix q4_w13_q5k =
                make_expert_matrix(q8_rng, 2 * k_q4.inter, k_q4.hidden, weights::ExpertFormat::q5_k, 0.03);
            const ExpertMatrix q4_w2_q5k =
                make_expert_matrix(q8_rng, k_q4.hidden, k_q4.inter, weights::ExpertFormat::q5_k, 0.03);
            const ExpertMatrix q4_w13_q6k =
                make_expert_matrix(q8_rng, 2 * k_q4.inter, k_q4.hidden, weights::ExpertFormat::q6_k, 0.03);
            const ExpertMatrix q4_w2_q6k =
                make_expert_matrix(q8_rng, k_q4.hidden, k_q4.inter, weights::ExpertFormat::q6_k, 0.03);
            for (int tokens : {16, 64, 200, 600}) {
                ok &= test_prefill_moe_q8(ctx, q8_rng, q4_w13_q5k, q4_w2_q6k,
                                          weights::GateUpLayout::split, tokens);
                ok &= test_prefill_moe_q8(ctx, q8_rng, q4_w13_q6k, q4_w2_q5k,
                                          weights::GateUpLayout::interleaved, tokens);
            }
        }

        {
            Rng arb_rng(20261207);
            ok &= test_arbitrary_route_topk_combine(ctx, arb_rng);
            ok &= test_topk_nonfinite(ctx);
            auto run_arb = [&](const moe::Shape& sh, weights::GateUpLayout layout,
                               std::initializer_list<weights::ExpertFormat> fmts,
                               bool conv_on_bf16 = false, double sd = 0.03) {
                for (auto fmt : fmts) {
                    const ExpertMatrix w13 = make_expert_matrix(arb_rng, 2 * sh.inter, sh.hidden, fmt, sd);
                    const ExpertMatrix w2 = make_expert_matrix(arb_rng, sh.hidden, sh.inter, fmt, sd);
                    ok &= test_arbitrary_decode(ctx, arb_rng, sh, w13, w2, layout, 1);
                    ok &= test_arbitrary_decode(ctx, arb_rng, sh, w13, w2, layout, 4,
                                                conv_on_bf16 && fmt == weights::ExpertFormat::bf16);
                    ok &= test_arbitrary_prefill(ctx, arb_rng, sh, w13, w2, layout, 64);
                }
            };
            run_arb({.hidden = 1536, .inter = 768, .experts = 32, .top_k = 4, .softcap_act = false},
                    weights::GateUpLayout::interleaved,
                    {weights::ExpertFormat::bf16, weights::ExpertFormat::int8,
                     weights::ExpertFormat::fp8, weights::ExpertFormat::nvfp4,
                     weights::ExpertFormat::mxfp8},
                    true);
            run_arb({.hidden = 3072, .inter = 1024, .experts = 64, .top_k = 6, .softcap_act = true},
                    weights::GateUpLayout::interleaved,
                    {weights::ExpertFormat::bf16, weights::ExpertFormat::int8,
                     weights::ExpertFormat::fp8, weights::ExpertFormat::nvfp4});
            run_arb({.hidden = 1024, .inter = 512, .experts = 16, .top_k = 2, .softcap_act = false},
                    weights::GateUpLayout::split,
                    {weights::ExpertFormat::bf16, weights::ExpertFormat::nvfp4,
                     weights::ExpertFormat::fp8_block});
            for (auto layout : {weights::GateUpLayout::split, weights::GateUpLayout::interleaved}) {
                run_arb({.hidden = 1024, .inter = 512, .experts = 16, .top_k = 2, .softcap_act = false},
                        layout,
                        {weights::ExpertFormat::q4_k, weights::ExpertFormat::q5_k,
                         weights::ExpertFormat::q6_k, weights::ExpertFormat::iq4_nl,
                         weights::ExpertFormat::iq4_xs},
                        false, 0.003);
            }
        }

        SEPPIA_TEST_CHECK(ok);
    });
}
