#include "l0_quant_helpers.h"

#include "kernels/common/s8tc_moe_layout.h"
#include "kernels/moe/cache.h"
#include "kernels/moe/moe.h"
#include "kernels/moe/nvfp4_decode.h"
#include "models/inkling2/arch.h"
#include "nn/moe.h"
#include "weights/repack_moe.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <optional>
#include <vector>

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

double swiglu_ref(double g, double u) noexcept { return swiglu_vals(rbf(g), rbf(u)); }

double act_ref(double g, double u, bool softcap_act) noexcept {
    const double gr = rbf(g), ur = rbf(u);
    return softcap_act ? swiglu_vals(gr, ur) : (silu_f64(gr) * ur);
}

std::size_t expert_code_bytes(weights::ExpertFormat fmt, int rows, int cols) {
    using F = weights::ExpertFormat;
    if (fmt == F::nvfp4) return sz(rows, cols / 2);
    if (fmt == F::mxfp8 || fmt == F::fp8_block || fmt == F::fp8 || fmt == F::int8) return sz(rows, cols);
    if (fmt == F::bf16) return sz(rows, cols) * 2u;
    return sz(rows) * weights::storage_bytes(gguf_storage_of(fmt), sz(cols)).value();
}

std::size_t expert_scale_bytes(weights::ExpertFormat fmt, int rows, int cols) {
    using F = weights::ExpertFormat;
    if (fmt == F::nvfp4) return sz(rows, cols / 16);
    if (fmt == F::mxfp8) return sz(rows, cols / 32);
    if (fmt == F::fp8_block) return sz(rows / 128, cols / 128) * sizeof(float);
    return 0;
}

struct ExpertMatrix {
    int rows = 0, cols = 0;
    weights::ExpertFormat fmt = weights::ExpertFormat::nvfp4;
    std::vector<float> decoded, decoded_exact;
    std::optional<DeviceArray<uint8_t>> codes, scales;
    std::optional<DeviceArray<float>> row_scales, factor;
};

ExpertMatrix make_expert_matrix(Rng& rng, int rows, int cols, weights::ExpertFormat fmt, double sd) {
    using F = weights::ExpertFormat;
    ExpertMatrix m;
    m.rows = rows;
    m.cols = cols;
    m.fmt = fmt;
    const std::size_t n = sz(k_e_alloc, rows, cols);
    m.decoded.resize(n);

    if (fmt == F::nvfp4) {
        std::vector<uint8_t> codes(n / 2), scales(n / 16);
        std::vector<float> factor(k_e_total, 0.0f);
        for (uint8_t& c : codes) c = static_cast<uint8_t>(rng.next());
        for (uint8_t& s : scales) s = f32_to_e4m3(static_cast<float>(rng.uniform(16.0, 448.0)));
        for (int e = 0; e < k_e_alloc; ++e) {
            factor[sz(e)] = static_cast<float>(rng.uniform(0.5, 1.5) * (sd / 0.03) * 0.002 / 448.0 * 64.0);
        }
        m.decoded_exact.resize(n);
        for (int e = 0; e < k_e_alloc; ++e) {
            for (int r = 0; r < rows; ++r) {
                const std::size_t ri = sz(e, rows) + sz(r);
                model::dequant_nvfp4_native_row_f32(&codes[ri * sz(cols / 2)], &scales[ri * sz(cols / 16)],
                                                    cols, &m.decoded_exact[ri * sz(cols)], factor[sz(e)]);
                for (int c = 0; c < cols; ++c) m.decoded[ri * sz(cols) + sz(c)] = round_bf16_f32(m.decoded_exact[ri * sz(cols) + sz(c)]);
            }
        }
        m.codes.emplace(codes);
        m.scales.emplace(scales);
        m.factor.emplace(factor);
    } else if (fmt == F::mxfp8) {
        std::vector<uint8_t> codes(n), scales(n / 32);
        for (uint8_t& c : codes) { c = static_cast<uint8_t>(rng.next()); if ((c & 0x7Fu) == 0x7Fu) c ^= 1u; }
        for (uint8_t& s : scales) s = static_cast<uint8_t>(112 + (rng.next() % 6));
        for (std::size_t i = 0; i < n; ++i) {
            m.decoded[i] = round_bf16_f32(fp8_e4m3_to_f32(codes[i]) * std::ldexp(1.0f, static_cast<int>(scales[i / 32]) - 127));
        }
        m.codes.emplace(codes);
        m.scales.emplace(scales);
    } else if (fmt == F::bf16) {
        m.decoded = randn_bf16(rng, n, sd);
        m.codes.emplace(as_bytes_vec(to_bf16(m.decoded)));
    } else if (fmt == F::fp8_block) {
        SEPPIA_TEST_CHECK((rows % 128) == 0 && (cols % 128) == 0);
        const int rb_n = rows / 128, cb_n = cols / 128;
        std::vector<uint8_t> codes(n);
        std::vector<float> bscales(sz(k_e_alloc, rb_n, cb_n));
        for (uint8_t& c : codes) { c = static_cast<uint8_t>(rng.next()); if ((c & 0x7Fu) == 0x7Fu) c ^= 1u; }
        for (int e = 0; e < k_e_alloc; ++e) {
            for (int rb = 0; rb < rb_n; ++rb) {
                for (int cb = 0; cb < cb_n; ++cb) {
                    const float sign = ((rb ^ cb) & 1) ? -1.0f : 1.0f;
                    const float step = ((rb + cb) & 1) ? 10.0f : 1.0f;
                    bscales[sz(e * rb_n + rb, cb_n) + sz(cb)] =
                        sign * static_cast<float>(sd / 16.0 * rng.uniform(0.5, 1.5)) * step;
                }
            }
        }
        m.decoded_exact.resize(n);
        for (int e = 0; e < k_e_alloc; ++e) {
            for (int r = 0; r < rows; ++r) {
                const std::size_t ri = sz(e, rows) + sz(r);
                for (int c = 0; c < cols; ++c) {
                    const float v = fp8_e4m3_to_f32(codes[ri * sz(cols) + sz(c)]) *
                                    bscales[sz(e * rb_n + r / 128, cb_n) + sz(c / 128)];
                    m.decoded_exact[ri * sz(cols) + sz(c)] = v;
                    m.decoded[ri * sz(cols) + sz(c)] = round_bf16_f32(v);
                }
            }
        }
        m.codes.emplace(codes);
        m.row_scales.emplace(bscales);
    } else if (fmt == F::fp8 || fmt == F::int8) {
        const bool is_fp8 = (fmt == F::fp8);
        std::vector<uint8_t> codes(n);
        std::vector<float> rscales = rand_uniform_vec(rng, sz(k_e_alloc, rows), 0.5 * sd / (is_fp8 ? 16.0 : 64.0),
                                                      1.5 * sd / (is_fp8 ? 16.0 : 64.0));
        for (uint8_t& c : codes) {
            if (is_fp8) { c = static_cast<uint8_t>(rng.next()); if ((c & 0x7Fu) == 0x7Fu) c ^= 1u; }
            else c = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(rng.next() % 255) - 127));
        }
        for (std::size_t ri = 0; ri < rscales.size(); ++ri) {
            for (int c = 0; c < cols; ++c) {
                const uint8_t raw = codes[ri * sz(cols) + sz(c)];
                const float v = is_fp8 ? fp8_e4m3_to_f32(raw) : static_cast<float>(static_cast<int8_t>(raw));
                m.decoded[ri * sz(cols) + sz(c)] = round_bf16_f32(v * rscales[ri]);
            }
        }
        m.codes.emplace(codes);
        m.row_scales.emplace(rscales);
    } else {
        const weights::Storage st = gguf_storage_of(fmt);
        const std::size_t row_bytes = weights::storage_bytes(st, sz(cols)).value();
        std::vector<uint8_t> raw(sz(k_e_alloc, rows) * row_bytes);
        m.decoded_exact.resize(n);
        for (int e = 0; e < k_e_alloc; ++e) {
            for (int r = 0; r < rows; ++r) {
                const std::size_t ri = sz(e, rows) + sz(r);
                uint8_t* rp = raw.data() + ri * row_bytes;
                fill_gguf_row(rng, st, rp, cols, sd, GgufProfile::moe);
                model::dequant_row_f32(st, rp, cols, &m.decoded_exact[ri * sz(cols)]);
                for (int c = 0; c < cols; ++c) {
                    m.decoded[ri * sz(cols) + sz(c)] =
                        round_bf16_f32(m.decoded_exact[ri * sz(cols) + sz(c)]);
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

struct MoeWs {
    DeviceArray<uint8_t> scratch;
    DeviceArray<uint32_t> counters;

    MoeWs(const moe::LaunchPolicy& pol, int max_m, int max_tok, const moe::Shape& sh = {}) {
        const auto wb = moe::workspace_bytes(pol, max_m, max_tok, sh);
        scratch = DeviceArray<uint8_t>(std::max<std::size_t>(wb.scratch_bytes, 256u));
        counters = DeviceArray<uint32_t>(std::max<std::size_t>(wb.counter_bytes / sizeof(uint32_t), 128u));
    }

    moe::Workspace view(bool with_cnt = true) {
        return {scratch.get(), scratch.bytes(), with_cnt ? counters.get() : nullptr,
                with_cnt ? counters.bytes() : 0};
    }
};

std::vector<int32_t> make_routing(Rng& rng, int m, int top_k = k_topk, int e_pool = k_e_alloc) {
    std::vector<int32_t> idx;
    idx.reserve(sz(m, top_k));
    for (int i = 0; i < m; ++i) {
        std::vector<int> p(sz(e_pool));
        std::iota(p.begin(), p.end(), 0);
        for (int k = e_pool - 1; k > 0; --k) std::swap(p[sz(k)], p[rng.next() % static_cast<uint64_t>(k + 1)]);
        idx.insert(idx.end(), p.begin(), p.begin() + top_k);
    }
    return idx;
}

std::vector<float> make_masked_logits(Rng& rng, int tokens, int experts, int e_pool,
                                      double sd = 2.0, float mask_val = -1e30f, bool draw_all = true) {
    std::vector<float> logits(sz(tokens, experts), mask_val);
    if (draw_all) {
        for (float& v : logits) v = static_cast<float>(rng.normal() * sd);
        for (int t = 0; t < tokens; ++t) {
            for (int e = e_pool; e < experts; ++e) logits[sz(t, experts) + sz(e)] = mask_val;
        }
    } else {
        for (int t = 0; t < tokens; ++t) {
            for (int e = 0; e < e_pool; ++e) logits[sz(t, experts) + sz(e)] = static_cast<float>(rng.normal() * sd);
        }
    }
    return logits;
}

std::vector<float> make_masked_bias(Rng& rng, int experts, int e_pool, bool with_bias) {
    if (!with_bias) return {};
    std::vector<float> bias(sz(experts));
    for (int e = 0; e < experts; ++e) {
        bias[sz(e)] = (e < e_pool) ? static_cast<float>(rng.uniform(-0.1, 0.1)) : -1e30f;
    }
    return bias;
}

struct PrefillSetup {
    std::vector<float> logits, bias, x;
    DeviceArray<float> d_logits, d_bias, d_wts;
    DeviceArray<int32_t> d_idx, d_counts;
    DeviceArray<uint16_t> d_x, d_act, d_down, d_out;
    MoeWs ws;
    moe::RouteWork work{};
    int tokens = 0;
    moe::Shape sh{};

    PrefillSetup(const GpuContext& ctx, Rng& rng, const moe::LaunchPolicy& pol, const moe::Shape& sh_,
                 int tokens_, bool use_softmax, double x_sd = 1.0, bool with_bias = false,
                 float mask_val = -1e30f, bool draw_all_logits = true)
        : logits(with_bias ? randn(rng, sz(tokens_, sh_.experts), 2.0)
                           : make_masked_logits(rng, tokens_, sh_.experts, std::min(k_e_alloc, sh_.experts),
                                                2.0, mask_val, draw_all_logits)),
          bias(make_masked_bias(rng, sh_.experts, std::min(k_e_alloc, sh_.experts), with_bias)),
          x(randn_bf16(rng, sz(tokens_, sh_.hidden), x_sd)),
          d_logits(logits), d_wts(sz(tokens_, sh_.top_k)), d_idx(sz(tokens_, sh_.top_k)),
          d_counts(sz(sh_.experts)), d_x(to_bf16(x)), d_act(sz(tokens_, sh_.top_k, sh_.inter)),
          d_down(sz(tokens_, sh_.top_k, sh_.hidden)), d_out(sz(tokens_, sh_.hidden)),
          ws(pol, 8, tokens_, sh_), work(moe::bind_route_work(ws.view(), tokens_, sh_)),
          tokens(tokens_), sh(sh_) {
        if (with_bias) d_bias = DeviceArray<float>(bias);
        d_act.poison_nan(ctx.stream.get());
        d_down.poison_nan(ctx.stream.get());
        moe::topk(d_logits.get(), with_bias ? d_bias.get() : nullptr, tokens, d_idx.get(),
                  d_wts.get(), d_counts.get(), ctx.stream.get(), sh,
                  use_softmax ? RouterScore::softmax : RouterScore::sigmoid);
        moe::route(d_idx.get(), tokens, work, ctx.stream.get());
    }

    std::vector<int> pos_of() const {
        const auto pdst = download_vec<int32_t>(work.pair_dst, sz(tokens, sh.top_k));
        std::vector<int> pos(pdst.size());
        for (std::size_t pp = 0; pp < pdst.size(); ++pp) pos[sz(pdst[pp])] = static_cast<int>(pp);
        return pos;
    }
};

std::vector<double> moe_up_ref(const std::vector<float>& x, const std::vector<int32_t>& idx,
                               const ExpertMatrix& w13, bool split, int m, const moe::Shape& sh,
                               bool round_act, bool exact_weight = false) {
    std::vector<double> out(sz(m, sh.top_k, sh.inter));
    const auto& w13_ref = (exact_weight && !w13.decoded_exact.empty()) ? w13.decoded_exact : w13.decoded;
    for (int mi = 0; mi < m; ++mi) {
        for (int k = 0; k < sh.top_k; ++k) {
            const int e = idx[sz(mi, sh.top_k) + sz(k)];
            for (int i = 0; i < sh.inter; ++i) {
                const int gr = split ? i : (2 * i), ur = split ? (sh.inter + i) : (2 * i + 1);
                const float* grow = &w13_ref[sz(e * 2 * sh.inter + gr, sh.hidden)];
                const float* urow = &w13_ref[sz(e * 2 * sh.inter + ur, sh.hidden)];
                double g = 0.0, u = 0.0;
                for (int h = 0; h < sh.hidden; ++h) {
                    const double xv = x[sz(mi, sh.hidden) + sz(h)];
                    g += static_cast<double>(grow[h]) * xv;
                    u += static_cast<double>(urow[h]) * xv;
                }
                const double act = act_ref(g, u, sh.softcap_act);
                out[sz(mi * sh.top_k + k, sh.inter) + sz(i)] = round_act ? rbf(act) : act;
            }
        }
    }
    return out;
}

template <typename ActT>
std::vector<double> moe_down_ref(const std::vector<ActT>& act, const std::vector<int32_t>& idx,
                                 const std::vector<float>& wts, const ExpertMatrix& w2, int m,
                                 const moe::Shape& sh, bool exact_weight = false,
                                 const std::vector<float>* tie_got = nullptr) {
    std::vector<double> out(sz(m, sh.hidden));
    const auto& w2_ref = (exact_weight && !w2.decoded_exact.empty()) ? w2.decoded_exact : w2.decoded;
    for (int mi = 0; mi < m; ++mi) {
        for (int c = 0; c < sh.hidden; ++c) {
            double sum = 0.0;
            double sum_lo = 0.0;
            double sum_hi = 0.0;
            for (int k = 0; k < sh.top_k; ++k) {
                const int e = idx[sz(mi, sh.top_k) + sz(k)];
                const float* row = &w2_ref[sz(e * sh.hidden + c, sh.inter)];
                double y = 0.0;
                for (int i = 0; i < sh.inter; ++i) {
                    y += static_cast<double>(row[i]) * static_cast<double>(act[sz(mi * sh.top_k + k, sh.inter) + sz(i)]);
                }
                const double w = static_cast<double>(wts[sz(mi, sh.top_k) + sz(k)]);
                sum += w * rbf(y);
                if (tie_got != nullptr) {
                    const auto [y0, y1] = bf16_tie_pair(y);
                    sum_lo += std::min(w * y0, w * y1);
                    sum_hi += std::max(w * y0, w * y1);
                }
            }
            const std::size_t o = sz(mi, sh.hidden) + sz(c);
            out[o] = (tie_got != nullptr)
                         ? std::clamp(static_cast<double>((*tie_got)[o]), rbf(sum_lo), rbf(sum_hi))
                         : rbf(sum);
        }
    }
    return out;
}

void conv4_ref(const std::vector<float>& got_hist, const std::vector<float>& st0,
               const std::vector<float>& cw, int m, int hidden, std::vector<double>& ref_out,
               std::vector<double>& ref_st) {
    ref_out.resize(sz(m, hidden));
    ref_st.resize(sz(3, hidden));
    const double inv_sqrt5 = 1.0 / std::sqrt(5.0);
    std::vector<double> ext(sz(m + 3));
    for (int c = 0; c < hidden; ++c) {
        for (int j = 0; j < 3; ++j) ext[sz(j)] = st0[sz(j, hidden) + sz(c)];
        for (int mi = 0; mi < m; ++mi) ext[sz(3 + mi)] = got_hist[sz(mi, hidden) + sz(c)];
        for (int mi = 0; mi < m; ++mi) {
            double a = 0.0;
            for (int j = 0; j < 4; ++j) a += static_cast<double>(cw[sz(c, 4) + sz(j)]) * ext[sz(mi + j)];
            ref_out[sz(mi, hidden) + sz(c)] = (a + ext[sz(mi + 3)]) * inv_sqrt5;
        }
        for (int j = 0; j < 3; ++j) ref_st[sz(j, hidden) + sz(c)] = ext[sz(m + j)];
    }
}

std::vector<double> moe_combine_ref(const std::vector<float>& down_g, const std::vector<float>& wts,
                                    int tokens, const moe::Shape& sh) {
    std::vector<double> out(sz(tokens, sh.hidden));
    for (int t = 0; t < tokens; ++t) {
        for (int c = 0; c < sh.hidden; ++c) {
            float acc = 0.0f;
            for (int k = 0; k < sh.top_k; ++k) {
                const float p = down_g[sz(t * sh.top_k + k, sh.hidden) + sz(c)] * wts[sz(t, sh.top_k) + sz(k)];
                acc = (k == 0) ? p : (acc + p);
            }
            out[sz(t, sh.hidden) + sz(c)] = rbf(acc);
        }
    }
    return out;
}

bool verify_route_tiles(const moe::RouteWork& work, const std::vector<int32_t>& got_idx, int tokens,
                        const moe::Shape& sh, const std::vector<int32_t>* ref_counts = nullptr) {
    const int32_t nt = download_vec<int32_t>(work.tiles_n, 1)[0];
    const auto tiles = download_vec<moe::TileDesc>(work.tiles, sz(nt));
    const int pairs = tokens * sh.top_k;
    const auto ptok = download_vec<int32_t>(work.pair_token, sz(pairs));
    const auto pdst = download_vec<int32_t>(work.pair_dst, sz(pairs));
    std::vector<int32_t> seen(sz(pairs), 0), tile_counts(sz(sh.experts), 0);
    bool ok = true;
    int covered = 0;
    for (const auto& tl : tiles) {
        covered += tl.pairs;
        if (tl.expert < 0 || tl.expert >= sh.experts || tl.pairs <= 0 || tl.pairs > work.tile_rows) ok = false;
        else tile_counts[sz(tl.expert)] += tl.pairs;
        for (int r = 0; r < tl.pairs; ++r) {
            const int pp = tl.pair_begin + r, dst = pdst[sz(pp)];
            if (dst < 0 || dst >= pairs || ptok[sz(pp)] != dst / sh.top_k || got_idx[sz(dst)] != tl.expert) ok = false;
            else ++seen[sz(dst)];
        }
    }
    for (int v : seen) if (v != 1) ok = false;
    if (covered != pairs) ok = false;
    if (ref_counts && tile_counts != *ref_counts) ok = false;
    return ok;
}

bool verify_cached_eviction(const GpuContext& ctx, Rng& rng, const ExpertMatrix& w13,
                            const ExpertMatrix& w2, weights::GateUpLayout layout,
                            const moe::Shape& sh, const char* tag) {
    constexpr int k_slots = 8;
    const weights::Expert ex = make_expert_desc(w13, w2, layout);
    const std::size_t s_w13 = w13.codes->bytes() / k_e_alloc, s_w2 = w2.codes->bytes() / k_e_alloc;
    const std::size_t s_w13s = w13.scales ? (w13.scales->bytes() / k_e_alloc)
                                          : (w13.row_scales ? (w13.row_scales->bytes() / k_e_alloc) : 0);
    const std::size_t s_w2s = w2.scales ? (w2.scales->bytes() / k_e_alloc)
                                        : (w2.row_scales ? (w2.row_scales->bytes() / k_e_alloc) : 0);
    DeviceArray<uint8_t> c_w13(s_w13 * k_slots), c_w2(s_w2 * k_slots),
        c_w13s(s_w13s * k_slots), c_w2s(s_w2s * k_slots);
    DeviceArray<float> c_w13f(w13.factor ? k_slots : 0), c_w2f(w2.factor ? k_slots : 0);
    DeviceArray<uint8_t> d_table(moe::cache::bytes(k_e_alloc, k_slots));

    moe::cache::Table tab = moe::cache::bind(d_table.get(), k_e_alloc, k_slots);
    auto add_plane = [&](const void* src, void* dst, std::size_t stride) {
        if (src && stride > 0) {
            tab.planes[tab.plane_count++] = {static_cast<const std::byte*>(src),
                                             static_cast<std::byte*>(dst), stride};
        }
    };
    add_plane(ex.w13, c_w13.get(), s_w13);
    add_plane(ex.w13_scale, c_w13s.get(), s_w13s);
    add_plane(ex.w13_factor, c_w13f.get(), w13.factor ? sizeof(float) : 0);
    add_plane(ex.w2, c_w2.get(), s_w2);
    add_plane(ex.w2_scale, c_w2s.get(), s_w2s);
    add_plane(ex.w2_factor, c_w2f.get(), w2.factor ? sizeof(float) : 0);
    moe::cache::seed(tab, ctx.stream.get());

    weights::Expert cex = ex;
    cex.w13 = c_w13.get();
    if (s_w13s > 0) cex.w13_scale = c_w13s.get();
    if (w13.factor) cex.w13_factor = c_w13f.get();
    cex.w2 = c_w2.get();
    if (s_w2s > 0) cex.w2_scale = c_w2s.get();
    if (w2.factor) cex.w2_factor = c_w2f.get();

    const auto pol = nn::moe_policy(ctx.facts, ctx.paths);
    MoeWs mws(pol, 1, 0, sh);
    mws.counters.zero(ctx.stream.get());
    DeviceArray<uint16_t> dx(to_bf16(randn_bf16(rng, sz(sh.hidden), 0.5))),
        dact_r(sz(sh.top_k, sh.inter)), dact_c(sz(sh.top_k, sh.inter));
    DeviceArray<float> dwts(rand_uniform_vec(rng, sz(sh.top_k), 0.2, 2.0)),
        dout_r(sz(sh.hidden)), dout_c(sz(sh.hidden));

    bool ok = true;
    for (int round = 0; round < 3; ++round) {
        std::vector<int32_t> idx(sz(sh.top_k));
        for (int k = 0; k < sh.top_k; ++k) idx[sz(k)] = (round * 3 + k) % k_e_alloc;
        DeviceArray<int32_t> didx(idx), dslot(sz(sh.top_k));
        dout_r.poison_nan(ctx.stream.get());
        dout_c.poison_nan(ctx.stream.get());
        moe::up(dx.get(), 1, didx.get(), ex, dact_r.get(), pol, ctx.stream.get(), sh);
        moe::down(dact_r.get(), 1, didx.get(), dwts.get(), ex, nullptr, nullptr, dout_r.get(),
                  nullptr, mws.view(), pol, ctx.stream.get(), sh);
        moe::cache::remap(tab, didx.get(), sh.top_k, dslot.get(), ctx.stream.get());
        moe::cache::fill(tab, ctx.facts.sms, ctx.stream.get());
        moe::up(dx.get(), 1, dslot.get(), cex, dact_c.get(), pol, ctx.stream.get(), sh);
        moe::down(dact_c.get(), 1, dslot.get(), dwts.get(), cex, nullptr, nullptr, dout_c.get(),
                  nullptr, mws.view(), pol, ctx.stream.get(), sh);
        ctx.sync();
        const auto gr = dout_r.download(), gc = dout_c.download();
        ok &= (std::memcmp(gr.data(), gc.data(), gr.size() * sizeof(float)) == 0);
    }
    std::printf("%s %s %d-plane moe::cache parity (forced evictions)\n", ok ? "PASS" : "FAIL", tag,
                tab.plane_count);
    return ok;
}

bool test_dequant(const GpuContext& ctx, const ExpertMatrix& w) {
    using F = weights::ExpertFormat;
    if (w.fmt != F::nvfp4 && w.fmt != F::mxfp8 && w.fmt != F::fp8_block) return true;
    const std::vector<int32_t> experts = {k_e_alloc - 1, 0, 3};
    DeviceArray<int32_t> de(experts);
    DeviceArray<uint16_t> out(experts.size() * sz(w.rows, w.cols));
    out.poison_nan(ctx.stream.get());
    const void* scales_ptr = w.scales ? static_cast<const void*>(w.scales->get())
                                      : (w.row_scales ? static_cast<const void*>(w.row_scales->get()) : nullptr);
    moe::dequant_experts(w.codes->get(), scales_ptr, w.factor ? w.factor->get() : nullptr, de.get(),
                         static_cast<int>(experts.size()), w.rows, w.cols, w.fmt, out.get(),
                         ctx.stream.get());
    ctx.sync();
    const auto got = bf16_download(out);
    std::size_t bad = 0;
    for (std::size_t s = 0; s < experts.size(); ++s) {
        for (std::size_t i = 0; i < sz(w.rows, w.cols); ++i) {
            bad += (got[s * sz(w.rows, w.cols) + i] != w.decoded[sz(experts[s]) * sz(w.rows, w.cols) + i]);
        }
    }
    const auto fn = weights::name_of(w.fmt);
    std::printf("%s dequant_experts %.*s [%d, %d]: %zu mismatches\n", bad == 0 ? "PASS" : "FAIL",
                static_cast<int>(fn.size()), fn.data(), w.rows, w.cols, bad);
    return bad == 0;
}

bool test_decode_up_down(const GpuContext& ctx, Rng& rng, const ExpertMatrix& w13,
                         const ExpertMatrix& w2, weights::GateUpLayout layout, int m,
                         gpu::MoeDownPath down_path, int sms_override = 0,
                         std::optional<gpu::MoeMmaPath> mma_override = std::nullopt) {
    const weights::Expert ex = make_expert_desc(w13, w2, layout);
    const std::vector<float> x = randn_bf16(rng, sz(m, k_h), 1.0);
    const std::vector<int32_t> idx = make_routing(rng, m);
    DeviceArray<uint16_t> dx(to_bf16(x)), dact(sz(m, k_topk, k_i));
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
    std::vector<double> ref_act(sz(m, k_topk, k_i)), rnd_act(ref_act.size());
    const auto& w13_ref =
        (w13.fmt == weights::ExpertFormat::nvfp4 && !w13.decoded_exact.empty())
            ? w13.decoded_exact
            : w13.decoded;
    for (int mi = 0; mi < m; ++mi) {
        for (int k = 0; k < k_topk; ++k) {
            const int e = idx[sz(mi, k_topk) + sz(k)];
            for (int i = 0; i < k_i; ++i) {
                const int gr = split ? i : (2 * i), ur = split ? (k_i + i) : (2 * i + 1);
                const float* grow = &w13_ref[sz(e * 2 * k_i + gr, k_h)];
                const float* urow = &w13_ref[sz(e * 2 * k_i + ur, k_h)];
                double g = 0.0, u = 0.0;
                for (int h = 0; h < k_h; ++h) {
                    const double xv = x[sz(mi, k_h) + sz(h)];
                    g += static_cast<double>(grow[h]) * xv;
                    u += static_cast<double>(urow[h]) * xv;
                }
                const std::size_t o = sz(mi * k_topk + k, k_i) + sz(i);
                const auto [g0, g1] = bf16_tie_pair(g);
                const auto [u0, u1] = bf16_tie_pair(u);
                const double base = swiglu_ref(g, u);
                double best = base, best_d = std::fabs(static_cast<double>(got_act[o]) - base);
                for (double gv : {g0, g1}) {
                    for (double uv : {u0, u1}) {
                        const double cand = swiglu_vals(gv, uv);
                        if (std::fabs(static_cast<double>(got_act[o]) - cand) < best_d) {
                            best_d = std::fabs(static_cast<double>(got_act[o]) - cand);
                            best = cand;
                        }
                    }
                }
                ref_act[o] = best;
                rnd_act[o] = rbf(base);
            }
        }
    }
    const auto fn13 = weights::name_of(w13.fmt), fn2 = weights::name_of(w2.fmt);
    char what[96];
    std::snprintf(what, sizeof(what), "moe::up %.*s/%s M=%d", static_cast<int>(fn13.size()),
                  fn13.data(), split ? "split" : "interleaved", m);
    const bool up_8bit = (w13.fmt == weights::ExpertFormat::q4_k || w13.fmt == weights::ExpertFormat::iq4_xs);
    bool ok = up_8bit ? check_rel_l2(what, got_act, ref_act, 0.02)
                      : OracleCheck{what, 1.0 / 64.0, 2e-3, 0.02}(got_act, ref_act, &rnd_act);

    const std::vector<float> act2 = randn_bf16(rng, sz(m, k_topk, k_i), 0.5),
                             wts = rand_uniform_vec(rng, sz(m, k_topk), 0.2, 2.0),
                             cw = randn(rng, sz(k_h, 4), 0.5),
                             st0 = randn_bf16(rng, sz(3, k_h), 0.3);
    DeviceArray<uint16_t> dact2(to_bf16(act2));
    DeviceArray<float> dwts(wts), dcw(cw), dst(st0), dout(sz(m, k_h)), dhist(sz(m, k_h));

    gpu::Paths p = up_paths;
    p.moe_down_nvfp4 = down_path;
    p.moe_down_mxfp8 = down_path;
    const moe::LaunchPolicy down_policy = nn::moe_policy(facts, p);
    MoeWs ws(down_policy, 8, 256);
    moe::down(dact2.get(), m, didx.get(), dwts.get(), ex, dcw.get(), dst.get(), dout.get(),
              dhist.get(), ws.view(), down_policy, ctx.stream.get());
    ctx.sync();
    const auto got_hist = dhist.download(), got_out = dout.download(), got_st = dst.download();

    const auto& w2_ref =
        (w2.fmt == weights::ExpertFormat::nvfp4 && !w2.decoded_exact.empty())
            ? w2.decoded_exact
            : w2.decoded;
    std::vector<double> ref_hist(got_hist.size()), rnd_hist(got_hist.size());
    for (int mi = 0; mi < m; ++mi) {
        for (int c = 0; c < k_h; ++c) {
            double sum = 0.0, sum_lo = 0.0, sum_hi = 0.0;
            for (int k = 0; k < k_topk; ++k) {
                const int e = idx[sz(mi, k_topk) + sz(k)];
                const float* row = &w2_ref[sz(e * k_h + c, k_i)];
                double y = 0.0;
                for (int i = 0; i < k_i; ++i) y += static_cast<double>(row[i]) * act2[sz(mi * k_topk + k, k_i) + sz(i)];
                const double w = wts[sz(mi, k_topk) + sz(k)];
                const auto [y0, y1] = bf16_tie_pair(y);
                sum += w * rbf(y);
                sum_lo += std::min(w * y0, w * y1);
                sum_hi += std::max(w * y0, w * y1);
            }
            const std::size_t o = sz(mi, k_h) + sz(c);
            ref_hist[o] = std::clamp(static_cast<double>(got_hist[o]), sum_lo, sum_hi);
            rnd_hist[o] = rbf(sum);
        }
    }
    const bool dn_8bit = (w2.fmt == weights::ExpertFormat::q4_k || w2.fmt == weights::ExpertFormat::iq4_xs);
    std::snprintf(what, sizeof(what), "moe::down %.*s M=%d (%s)", static_cast<int>(fn2.size()),
                  fn2.data(), m, down_path == gpu::MoeDownPath::split_k ? "split_k" : "persistent");
    ok &= dn_8bit ? check_rel_l2(what, got_hist, ref_hist, 0.02)
                  : OracleCheck{what, 1.0 / 64.0, 1e-4, 0.02}(got_hist, ref_hist, &rnd_hist);

    std::vector<double> ref_out, ref_st;
    conv4_ref(got_hist, st0, cw, m, k_h, ref_out, ref_st);
    double big = 0.0;
    for (float v : got_hist) big = std::max(big, static_cast<double>(std::fabs(v)));
    for (float v : st0) big = std::max(big, static_cast<double>(std::fabs(v)));
    ok &= OracleCheck{"moe::down conv_out", 1e-5, 4e-7 * big + 1e-6, 1.0}(got_out, ref_out);
    ok &= OracleCheck{"moe::down conv_state", 0.0, 0.0, 0.0}(got_st, ref_st);
    return ok;
}

bool test_prefill_moe(const GpuContext& ctx, Rng& rng, const ExpertMatrix& w13,
                      const ExpertMatrix& w2, weights::GateUpLayout layout, int tokens) {
    const moe::Shape sh{};
    const auto pol = nn::moe_policy(ctx.facts, ctx.paths);
    PrefillSetup pf(ctx, rng, pol, sh, tokens, false, 1.0, true);
    const weights::Expert ex = make_expert_desc(w13, w2, layout);
    moe::wgemm_gate_up(ex, pf.d_x.get(), tokens, pf.work, pf.d_act.get(), nn::moe_policy(ctx.facts), ctx.stream.get());
    moe::wgemm_down(ex, pf.d_act.get(), tokens, pf.work, pf.d_down.get(), nn::moe_policy(ctx.facts), ctx.stream.get());
    moe::combine(pf.d_down.get(), pf.d_wts.get(), tokens, pf.d_out.get(), ctx.stream.get());
    ctx.sync();

    const auto idx = pf.d_idx.download();
    const auto wts = pf.d_wts.download();
    bool ok = verify_route_tiles(pf.work, idx, tokens, sh);
    for (int t = 0; t < tokens; ++t) {
        std::vector<int> order(k_e_total);
        std::iota(order.begin(), order.end(), 0);
        std::vector<double> s(k_e_total);
        for (int e = 0; e < k_e_total; ++e) s[sz(e)] = sigmoid_f64(pf.logits[sz(t, k_e_total) + sz(e)]);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            return s[sz(a)] + pf.bias[sz(a)] > s[sz(b)] + pf.bias[sz(b)];
        });
        double sum = 0.0;
        for (int k = 0; k < k_topk; ++k) sum += s[sz(order[sz(k)])];
        for (int k = 0; k < k_topk; ++k) {
            const std::size_t off = sz(t, k_topk) + sz(k);
            const double ref_w = s[sz(order[sz(k)])] / (sum + 1e-20) * 8.0;
            if (idx[off] != order[sz(k)] || std::fabs(wts[off] - ref_w) > 1e-5 * ref_w + 1e-7) ok = false;
        }
    }

    const auto act_g = bf16_download(pf.d_act), down_g = bf16_download(pf.d_down), out_g = bf16_download(pf.d_out);
    const auto pos = pf.pos_of();
    const bool split = (layout == weights::GateUpLayout::split);
    std::vector<float> got_a, got_d;
    std::vector<double> ref_a, ref_d;
    for (int t = 0; t < tokens; t += 17) {
        for (int k = 0; k < k_topk; ++k) {
            const int dst = t * k_topk + k, e = idx[sz(dst)], pp = pos[sz(dst)];
            for (int i = 0; i < k_i; i += 19) {
                const int gr = split ? i : (2 * i), ur = split ? (k_i + i) : (2 * i + 1);
                const float* grow = &w13.decoded[sz(e * 2 * k_i + gr, k_h)];
                const float* urow = &w13.decoded[sz(e * 2 * k_i + ur, k_h)];
                double g = 0.0, u = 0.0;
                for (int c = 0; c < k_h; ++c) {
                    const double xv = pf.x[sz(t, k_h) + sz(c)];
                    g += static_cast<double>(grow[c]) * xv;
                    u += static_cast<double>(urow[c]) * xv;
                }
                ref_a.push_back(swiglu_ref(g, u));
                got_a.push_back(act_g[sz(pp, k_i) + sz(i)]);
            }
            for (int n = 0; n < k_h; n += 31) {
                double acc = 0.0;
                const float* drow = &w2.decoded[sz(e * k_h + n, k_i)];
                for (int c = 0; c < k_i; ++c) acc += static_cast<double>(drow[c]) * act_g[sz(pp, k_i) + sz(c)];
                ref_d.push_back(acc);
                got_d.push_back(down_g[sz(dst, k_h) + sz(n)]);
            }
        }
    }
    const auto fn13 = weights::name_of(w13.fmt), fn2 = weights::name_of(w2.fmt);
    char what[96];
    std::snprintf(what, sizeof(what), "wgemm_gate_up %.*s/%s T=%d", static_cast<int>(fn13.size()),
                  fn13.data(), split ? "split" : "interleaved", tokens);
    ok &= OracleCheck{what, 1.0 / 64.0, 2e-3, 1.0}(got_a, ref_a);
    std::snprintf(what, sizeof(what), "wgemm_down %.*s T=%d", static_cast<int>(fn2.size()), fn2.data(), tokens);
    ok &= OracleCheck{what, 1.0 / 64.0, 1e-3, 1.0}(got_d, ref_d);
    ok &= OracleCheck{"moe::combine", 0.0, 0.0, 0.0}(out_g, moe_combine_ref(down_g, wts, tokens, sh));
    return ok;
}

enum class PrefillQuant { fp8, int8 };

bool test_prefill_moe_quant(const GpuContext& ctx, Rng& rng, const ExpertMatrix& w13,
                            const ExpertMatrix& w2, int tokens, PrefillQuant mode) {
    const bool is_fp8 = (mode == PrefillQuant::fp8);
    const auto pol = nn::moe_policy(ctx.facts);
    const bool sup = is_fp8 ? (moe::wgemm_fp8_supported(w13.fmt, weights::GateUpLayout::interleaved, true, pol) &&
                               moe::wgemm_fp8_supported(w2.fmt, weights::GateUpLayout::interleaved, false, pol))
                            : (moe::wgemm_int8_supported(w13.fmt, weights::GateUpLayout::interleaved, true, pol) &&
                               moe::wgemm_int8_supported(w2.fmt, weights::GateUpLayout::interleaved, false, pol));
    if (!sup) return true;

    PrefillSetup pf(ctx, rng, nn::moe_policy(ctx.facts, ctx.paths), {}, tokens, false, 1.0, true);
    const weights::Expert ex = make_expert_desc(w13, w2, weights::GateUpLayout::interleaved);
    DeviceArray<float> d_x_sc(sz(tokens)), d_act_sc(sz(tokens, k_topk));
    std::vector<double> x_q_vals(sz(tokens, k_h)), act_q_vals(sz(tokens, k_topk, k_i));
    if (is_fp8) {
        DeviceArray<uint8_t> d_xq(x_q_vals.size()), d_aq(act_q_vals.size());
        moe::quantize_fp8(pf.d_x.get(), tokens, k_h, d_xq.get(), d_x_sc.get(), ctx.stream.get());
        moe::wgemm_gate_up_fp8(ex, d_xq.get(), d_x_sc.get(), tokens, pf.work, pf.d_act.get(), pol, ctx.stream.get());
        moe::quantize_fp8(pf.d_act.get(), tokens * k_topk, k_i, d_aq.get(), d_act_sc.get(), ctx.stream.get());
        moe::wgemm_down_fp8(ex, d_aq.get(), d_act_sc.get(), tokens, pf.work, pf.d_down.get(), pol, ctx.stream.get());
        ctx.sync();
        const auto hx = d_xq.download(), ha = d_aq.download();
        for (std::size_t i = 0; i < hx.size(); ++i) x_q_vals[i] = fp8_e4m3_to_f32(hx[i]);
        for (std::size_t i = 0; i < ha.size(); ++i) act_q_vals[i] = fp8_e4m3_to_f32(ha[i]);
    } else {
        DeviceArray<int8_t> d_xq(x_q_vals.size()), d_aq(act_q_vals.size());
        moe::quantize_int8(pf.d_x.get(), tokens, k_h, d_xq.get(), d_x_sc.get(), ctx.stream.get());
        moe::wgemm_gate_up_int8(ex, d_xq.get(), d_x_sc.get(), tokens, pf.work, pf.d_act.get(), pol, ctx.stream.get());
        moe::quantize_int8(pf.d_act.get(), tokens * k_topk, k_i, d_aq.get(), d_act_sc.get(), ctx.stream.get());
        moe::wgemm_down_int8(ex, d_aq.get(), d_act_sc.get(), tokens, pf.work, pf.d_down.get(), pol, ctx.stream.get());
        ctx.sync();
        const auto hx = d_xq.download(), ha = d_aq.download();
        for (std::size_t i = 0; i < hx.size(); ++i) x_q_vals[i] = static_cast<double>(hx[i]);
        for (std::size_t i = 0; i < ha.size(); ++i) act_q_vals[i] = static_cast<double>(ha[i]);
    }

    const auto idx = pf.d_idx.download(), pos = pf.pos_of();
    const auto x_sc = d_x_sc.download(), act_sc = d_act_sc.download();
    const auto act_g = bf16_download(pf.d_act), down_g = bf16_download(pf.d_down);
    bool ok = true;
    const float inv_qmax = is_fp8 ? (1.0f / 448.0f) : (1.0f / 127.0f);
    for (int t = 0; t < tokens; t += 17) {
        float amax = 0.0f;
        for (int c = 0; c < k_h; ++c) amax = std::max(amax, std::fabs(pf.x[sz(t, k_h) + sz(c)]));
        const float rs = amax * inv_qmax;
        if (std::fabs(x_sc[sz(t)] - rs) > 1e-6f * rs + 1e-7f) ok = false;
    }

    const auto w13_c = w13.codes->download(), w13_s = w13.scales->download();
    const auto w13_f = w13.factor ? w13.factor->download() : std::vector<float>{};
    const auto w2_c = w2.codes->download(), w2_s = w2.scales->download();
    const auto w2_f = w2.factor ? w2.factor->download() : std::vector<float>{};
    constexpr float k_e2m1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    auto row_exact = [&](const std::vector<uint8_t>& codes, const std::vector<uint8_t>& scales,
                         const std::vector<float>& factor, weights::ExpertFormat fmt, int rows,
                         int cols, int e, int r, std::vector<double>& out_raw,
                         std::vector<double>& out_q) {
        out_raw.resize(sz(cols));
        out_q.resize(sz(cols));
        const std::size_t ri = sz(e, rows) + sz(r);
        if (fmt == weights::ExpertFormat::nvfp4) {
            std::vector<float> tmp(sz(cols));
            model::dequant_nvfp4_native_row_f32(&codes[ri * sz(cols / 2)], &scales[ri * sz(cols / 16)],
                                                cols, tmp.data(), factor[sz(e)]);
            for (int c = 0; c < cols; ++c) out_raw[sz(c)] = tmp[sz(c)];
            const uint8_t *rc = &codes[ri * sz(cols / 2)], *rs = &scales[ri * sz(cols / 16)];
            const int gcols = is_fp8 ? 32 : 64, gblks = gcols / 16;
            const float target = is_fp8 ? 64.0f : 20.0f;
            for (int g0 = 0; g0 < cols; g0 += gcols) {
                uint8_t sb_max = 0;
                for (int b = 0; b < gblks; ++b) sb_max = std::max(sb_max, rs[g0 / 16 + b]);
                const float smax = fp8_e4m3_to_f32(sb_max);
                const float inv = smax > 0.0f ? (is_fp8 ? (target / smax) : (target * (1.0f / smax))) : 0.0f;
                const double gsc = static_cast<double>(smax) * (factor[sz(e)] / target);
                for (int b = 0; b < gblks; ++b) {
                    const float rsc = fp8_e4m3_to_f32(rs[g0 / 16 + b]) * inv;
                    for (int j = 0; j < 16; ++j) {
                        const int c = g0 + b * 16 + j;
                        const uint8_t nib = (c & 1) ? (rc[c / 2] >> 4) : (rc[c / 2] & 0xFu);
                        const double mag = is_fp8 ? fp8_e4m3_to_f32(f32_to_e4m3(k_e2m1[nib & 7u] * rsc))
                                                  : (std::fmaf(k_e2m1[nib & 7u], rsc, 12582912.0f) - 12582912.0f);
                        out_q[sz(c)] = ((nib & 8u) ? -mag : mag) * gsc;
                    }
                }
            }
        } else {
            for (int c = 0; c < cols; ++c) {
                const std::size_t i = ri * sz(cols) + sz(c);
                const double sc = std::ldexp(1.0, static_cast<int>(scales[i / 32]) - 127);
                const double v = fp8_e4m3_to_f32(codes[i]) * sc;
                out_raw[sz(c)] = v;
                if (is_fp8) {
                    out_q[sz(c)] = v;
                } else {
                    const uint32_t b = codes[i], exp = (b >> 3) & 0xFu, m = ((b & 7u) | 8u) << 3, sh = 15u - exp;
                    const int mag = static_cast<int>((m + ((1u << sh) >> 1)) >> sh);
                    out_q[sz(c)] = static_cast<double>((b & 0x80u) ? -mag : mag) * 4.0 * sc;
                }
            }
        }
    };

    std::vector<float> got_a, got_d;
    std::vector<double> ref_a, ref_d, raw_a, raw_d, grow, urow, drow, grow_q, urow_q, drow_q;
    for (int t = 0; t < tokens; t += 17) {
        const double xs = x_sc[sz(t)];
        for (int k = 0; k < k_topk; ++k) {
            const int dst = t * k_topk + k, e = idx[sz(dst)], pp = pos[sz(dst)];
            for (int i = 0; i < k_i; i += 19) {
                row_exact(w13_c, w13_s, w13_f, w13.fmt, 2 * k_i, k_h, e, 2 * i, grow, grow_q);
                row_exact(w13_c, w13_s, w13_f, w13.fmt, 2 * k_i, k_h, e, 2 * i + 1, urow, urow_q);
                double g = 0, u = 0, gq = 0, uq = 0;
                for (int c = 0; c < k_h; ++c) {
                    const double xv = x_q_vals[sz(t, k_h) + sz(c)] * xs;
                    g += grow[sz(c)] * xv; u += urow[sz(c)] * xv;
                    gq += grow_q[sz(c)] * xv; uq += urow_q[sz(c)] * xv;
                }
                raw_a.push_back(swiglu_ref(g, u)); ref_a.push_back(swiglu_ref(gq, uq));
                got_a.push_back(act_g[sz(pp, k_i) + sz(i)]);
            }
            const double as = act_sc[sz(pp)];
            for (int n = 0; n < k_h; n += 31) {
                row_exact(w2_c, w2_s, w2_f, w2.fmt, k_h, k_i, e, n, drow, drow_q);
                double acc = 0, acc_q = 0;
                for (int c = 0; c < k_i; ++c) {
                    const double av = act_q_vals[sz(pp, k_i) + sz(c)] * as;
                    acc += drow[sz(c)] * av; acc_q += drow_q[sz(c)] * av;
                }
                raw_d.push_back(acc); ref_d.push_back(acc_q);
                got_d.push_back(down_g[sz(dst, k_h) + sz(n)]);
            }
        }
    }
    const char* tag = is_fp8 ? "fp8" : "int8";
    const auto fn13 = weights::name_of(w13.fmt), fn2 = weights::name_of(w2.fmt);
    char what[96];
    std::snprintf(what, sizeof(what), "wgemm_gate_up_%s %.*s T=%d", tag, static_cast<int>(fn13.size()), fn13.data(), tokens);
    ok &= OracleCheck{what, 1.0 / 64.0, 2e-3 + 2e-3 * rms(ref_a), 1.0}(got_a, ref_a);
    std::snprintf(what, sizeof(what), "wgemm_down_%s %.*s T=%d", tag, static_cast<int>(fn2.size()), fn2.data(), tokens);
    ok &= OracleCheck{what, 1.0 / 64.0, 1e-3 + 2e-3 * rms(ref_d), 1.0}(got_d, ref_d);
    const double l2_a = rel_l2(got_a, raw_a), l2_d = rel_l2(got_d, raw_d);
    const double l2_bar = is_fp8 ? (w13.fmt == weights::ExpertFormat::nvfp4 ? 0.03 : 0.005) : 0.015;
    ok &= (l2_a <= l2_bar && l2_d <= l2_bar);
    std::printf("  %s rel_l2 (%.*s T=%d): up=%.5f down=%.5f\n", is_fp8 ? "FP8" : "INT8",
                static_cast<int>(fn13.size()), fn13.data(), tokens, l2_a, l2_d);
    return ok;
}

bool test_prefill_moe_q8(const GpuContext& ctx, Rng& rng, const ExpertMatrix& w13,
                         const ExpertMatrix& w2, weights::GateUpLayout layout, int tokens) {
    constexpr moe::Shape k_sh = nn::moe_shape(ModelConfig::qwen4_35b_a3b());
    const moe::LaunchPolicy pol = nn::moe_policy(ctx.facts);
    const bool q8_up = moe::wgemm_q8_supported(w13.fmt, layout, true, pol, k_sh);
    const bool q8_dn = moe::wgemm_q8_supported(w2.fmt, weights::GateUpLayout::interleaved, false, pol, k_sh);
    PrefillSetup pf(ctx, rng, nn::moe_policy(ctx.facts, ctx.paths), k_sh, tokens, true);
    const weights::Expert ex = make_expert_desc(w13, w2, layout);
    DeviceArray<int8_t> d_xi(sz(tokens, k_sh.hidden)), d_ai(sz(tokens, k_sh.top_k, k_sh.inter));
    DeviceArray<float> d_xds(sz(tokens, k_sh.hidden / 32) * 2), d_ads(sz(tokens, k_sh.top_k, k_sh.inter / 32) * 2);

    if (q8_up) {
        moe::quantize_q8(pf.d_x.get(), tokens, k_sh.hidden, d_xi.get(), d_xds.get(), ctx.stream.get());
        moe::wgemm_gate_up_q8(ex, d_xi.get(), d_xds.get(), tokens, pf.work, pf.d_act.get(), pol, ctx.stream.get());
    } else {
        moe::wgemm_gate_up(ex, pf.d_x.get(), tokens, pf.work, pf.d_act.get(), pol, ctx.stream.get());
    }
    if (q8_dn) {
        moe::quantize_q8(pf.d_act.get(), tokens * k_sh.top_k, k_sh.inter, d_ai.get(), d_ads.get(), ctx.stream.get());
        moe::wgemm_down_q8(ex, d_ai.get(), d_ads.get(), tokens, pf.work, pf.d_down.get(), pol, ctx.stream.get());
    } else {
        moe::wgemm_down(ex, pf.d_act.get(), tokens, pf.work, pf.d_down.get(), pol, ctx.stream.get());
    }
    ctx.sync();

    const auto idx = pf.d_idx.download(), pos = pf.pos_of();
    const auto act_g = bf16_download(pf.d_act), down_g = bf16_download(pf.d_down);
    const bool split = (layout == weights::GateUpLayout::split);
    std::vector<double> act_ref, dn_ref;
    std::vector<float> act_got, dn_got;
    for (int t = 0; t < tokens; t += std::max(1, tokens / 16)) {
        for (int k = 0; k < k_sh.top_k; ++k) {
            const int dst = t * k_sh.top_k + k, pp = pos[sz(dst)], e = idx[sz(dst)];
            std::vector<double> act_row(sz(k_sh.inter));
            for (int i = 0; i < k_sh.inter; ++i) {
                const int gr = split ? i : (2 * i), ur = split ? (k_sh.inter + i) : (2 * i + 1);
                const float* grow = &w13.decoded[sz(e * 2 * k_sh.inter + gr, k_sh.hidden)];
                const float* urow = &w13.decoded[sz(e * 2 * k_sh.inter + ur, k_sh.hidden)];
                double g = 0, u = 0;
                for (int h = 0; h < k_sh.hidden; ++h) {
                    const double xv = pf.x[sz(t, k_sh.hidden) + sz(h)];
                    g += static_cast<double>(grow[h]) * xv;
                    u += static_cast<double>(urow[h]) * xv;
                }
                act_row[sz(i)] = silu_f64(g) * u;
                act_ref.push_back(act_row[sz(i)]);
                act_got.push_back(act_g[sz(pp, k_sh.inter) + sz(i)]);
            }
            for (int c = 0; c < k_sh.hidden; c += 16) {
                const float* drow = &w2.decoded[sz(e * k_sh.hidden + c, k_sh.inter)];
                double y = 0;
                for (int i = 0; i < k_sh.inter; ++i) y += static_cast<double>(drow[i]) * act_row[sz(i)];
                dn_ref.push_back(y);
                dn_got.push_back(down_g[sz(dst, k_sh.hidden) + sz(c)]);
            }
        }
    }
    const double l2_a = rel_l2(act_got, act_ref), l2_d = rel_l2(dn_got, dn_ref);
    const bool ok = std::isfinite(l2_a) && std::isfinite(l2_d) && l2_a < 0.015 && l2_d < 0.015;
    const auto fn13 = weights::name_of(w13.fmt), fn2 = weights::name_of(w2.fmt);
    std::printf("%s Q8 prefill (%.*s/%s -> %.*s T=%d): rel_l2 up=%.5f down=%.5f\n", ok ? "PASS" : "FAIL",
                static_cast<int>(fn13.size()), fn13.data(), split ? "split" : "interleaved",
                static_cast<int>(fn2.size()), fn2.data(), tokens, l2_a, l2_d);
    return ok;
}

bool test_qwen4_decode_up_down(const GpuContext& ctx, Rng& rng, const ExpertMatrix& w13,
                               const ExpertMatrix& w2, weights::GateUpLayout layout, int m) {
    constexpr moe::Shape k_sh = nn::moe_shape(ModelConfig::qwen4_35b_a3b());
    const weights::Expert ex = make_expert_desc(w13, w2, layout);
    const std::vector<float> x = randn_bf16(rng, sz(m, k_sh.hidden), 1.0),
                             act2 = randn_bf16(rng, sz(m, k_sh.top_k, k_sh.inter), 0.5),
                             wts = rand_uniform_vec(rng, sz(m, k_sh.top_k), 0.2, 2.0);
    const std::vector<int32_t> idx = make_routing(rng, m);
    DeviceArray<uint16_t> dx(to_bf16(x)), dact(sz(m, k_sh.top_k, k_sh.inter)), dact2(to_bf16(act2));
    DeviceArray<int32_t> didx(idx);
    DeviceArray<float> dwts(wts), dout(sz(m, k_sh.hidden));

    const auto pol = nn::moe_policy(ctx.facts, ctx.paths);
    MoeWs mws(pol, m, 0, k_sh);
    moe::up(dx.get(), m, didx.get(), ex, dact.get(), pol, ctx.stream.get(), k_sh);
    moe::down(dact2.get(), m, didx.get(), dwts.get(), ex, nullptr, nullptr, dout.get(), nullptr,
              mws.view(), pol, ctx.stream.get(), k_sh);
    ctx.sync();

    const bool split = (layout == weights::GateUpLayout::split);
    const auto fn13 = weights::name_of(w13.fmt), fn2 = weights::name_of(w2.fmt);
    char tag[96];
    std::snprintf(tag, sizeof(tag), "qwen4 moe::up %.*s/%s M=%d", static_cast<int>(fn13.size()),
                  fn13.data(), split ? "split" : "interleaved", m);
    bool ok = check_rel_l2(tag, bf16_download(dact), moe_up_ref(x, idx, w13, split, m, k_sh, false), 0.015);
    const auto ref_out = moe_down_ref(act2, idx, wts, w2, m, k_sh);
    std::snprintf(tag, sizeof(tag), "qwen4 moe::down %.*s M=%d", static_cast<int>(fn2.size()), fn2.data(), m);
    ok &= check_rel_l2(tag, dout.download(), ref_out, 0.015);

    if (m == 1) {
        moe::LaunchPolicy pol188 = pol;
        pol188.sms = 188;
        dout.poison_nan(ctx.stream.get());
        moe::down(dact2.get(), 1, didx.get(), dwts.get(), ex, nullptr, nullptr, dout.get(), nullptr,
                  mws.view(), pol188, ctx.stream.get(), k_sh);
        ctx.sync();
        ok &= check_rel_l2("qwen4 moe::down M=1 (sms=188)", dout.download(), ref_out, 0.015);
    }
    if (m == 8) {
        DeviceArray<uint8_t> dmask(std::vector<uint8_t>{0x01, 0x03, 0x05, 0x0B, 0x13, 0x25, 0x4B, 0x81});
        DeviceArray<float> dconv_w(randn(rng, sz(k_sh.hidden, 4), 0.2)),
            dconv_st(randn(rng, sz(k_sh.hidden, 3), 0.2)), dconv_h82(sz(m, k_sh.hidden)),
            dconv_h188(sz(m, k_sh.hidden)), dout82(sz(m, k_sh.hidden)),
            dout188(sz(m, k_sh.hidden)), dout188_b(sz(m, k_sh.hidden));
        moe::LaunchPolicy pol82 = pol, pol188 = pol;
        pol82.sms = 82;
        pol188.sms = 188;
        MoeWs mws188(pol188, m, 0, k_sh);
        auto run_tree = [&](MoeWs& w, const moe::LaunchPolicy& lp, DeviceArray<float>& o, DeviceArray<float>& h) {
            w.scratch.poison(0xFF, ctx.stream.get());
            o.poison_nan(ctx.stream.get());
            h.poison_nan(ctx.stream.get());
            moe::down_tree(dact2.get(), m, didx.get(), dwts.get(), ex, dconv_w.get(), dconv_st.get(),
                           o.get(), h.get(), dmask.get(), w.view(), lp, ctx.stream.get(), k_sh);
        };
        run_tree(mws, pol82, dout82, dconv_h82);
        run_tree(mws188, pol188, dout188, dconv_h188);
        run_tree(mws188, pol188, dout188_b, dconv_h188);
        ctx.sync();
        const auto h_o82 = dout82.download(), h_o188 = dout188.download(),
                   h_o188_b = dout188_b.download(), h_c188 = dconv_h188.download();
        const double l2_cross = rel_l2(h_o188, to_f64_vec(h_o82)), l2_hist = rel_l2(h_c188, ref_out);
        const bool rep_eq = std::memcmp(h_o188.data(), h_o188_b.data(), h_o188.size() * sizeof(float)) == 0;
        const bool ok_t = rep_eq && std::isfinite(l2_cross) && l2_cross < 1e-4 && std::isfinite(l2_hist) && l2_hist < 0.015;
        std::printf("%s qwen4 moe::down_tree %.*s M=8 (sms82 vs sms188): rep_eq=%d cross_l2=%.6f hist_rel_l2=%.5f\n",
                    ok_t ? "PASS" : "FAIL", static_cast<int>(fn2.size()), fn2.data(), int(rep_eq), l2_cross, l2_hist);
        ok &= ok_t;
    }
    if (m > 1 && (w2.fmt == weights::ExpertFormat::q5_k || w2.fmt == weights::ExpertFormat::q6_k)) {
        moe::Workspace empty_ws{};
        moe::down(dact2.get(), m, didx.get(), dwts.get(), ex, nullptr, nullptr, dout.get(), nullptr,
                  empty_ws, pol, ctx.stream.get(), k_sh);
        ctx.sync();
        ok &= check_rel_l2("qwen4 moe::down (noscr)", dout.download(), ref_out, 0.015);
    }
    return ok;
}

bool test_qwen4_cached_kquant(const GpuContext& ctx, Rng& rng, const ExpertMatrix& w13,
                              const ExpertMatrix& w2, weights::GateUpLayout layout) {
    constexpr moe::Shape k_sh = nn::moe_shape(ModelConfig::qwen4_35b_a3b());
    const std::size_t w13_stride = w13.codes->bytes() / k_e_alloc, w2_stride = w2.codes->bytes() / k_e_alloc;
    const bool split = (layout == weights::GateUpLayout::split);
    bool ok = true;
    for (int m : {1, 8}) {
        const int slots = (m == 1) ? 8 : k_e_alloc;
        DeviceArray<uint8_t> c13(w13_stride * slots), c2(w2_stride * slots),
            d_tab(moe::cache::bytes(k_e_alloc, slots));
        moe::cache::Table tab = moe::cache::bind(d_tab.get(), k_e_alloc, slots);
        tab.planes[0] = {reinterpret_cast<const std::byte*>(w13.codes->get()),
                         reinterpret_cast<std::byte*>(c13.get()), w13_stride};
        tab.planes[1] = {reinterpret_cast<const std::byte*>(w2.codes->get()),
                         reinterpret_cast<std::byte*>(c2.get()), w2_stride};
        tab.plane_count = 2;
        moe::cache::seed(tab, ctx.stream.get());

        weights::Expert cex{};
        cex.w13 = c13.get(); cex.w2 = c2.get(); cex.w13_format = w13.fmt; cex.w2_format = w2.fmt; cex.gate_up = layout;
        std::vector<int32_t> idx(sz(m, k_sh.top_k));
        for (int mi = 0; mi < m; ++mi) for (int k = 0; k < k_sh.top_k; ++k) idx[sz(mi, k_sh.top_k) + sz(k)] = (k + 2) % k_e_alloc;
        const auto x = randn_bf16(rng, sz(m, k_sh.hidden), 1.0);
        const auto wts = rand_uniform_vec(rng, sz(m, k_sh.top_k), 0.2, 2.0);
        DeviceArray<uint16_t> dx(to_bf16(x)), dact(sz(m, k_sh.top_k, k_sh.inter));
        DeviceArray<int32_t> didx(idx), dslot(idx.size());
        DeviceArray<float> dwts(wts), dout(sz(m, k_sh.hidden));
        const auto pol = nn::moe_policy(ctx.facts, ctx.paths);
        MoeWs mws(pol, m, 0, k_sh);

        moe::cache::remap(tab, didx.get(), static_cast<int>(idx.size()), dslot.get(), ctx.stream.get());
        moe::cache::fill(tab, ctx.facts.sms, ctx.stream.get());
        moe::up(dx.get(), m, dslot.get(), cex, dact.get(), pol, ctx.stream.get(), k_sh);
        moe::down(dact.get(), m, dslot.get(), dwts.get(), cex, nullptr, nullptr, dout.get(), nullptr,
                  mws.view(), pol, ctx.stream.get(), k_sh);
        ctx.sync();

        const auto ref_out = moe_down_ref(moe_up_ref(x, idx, w13, split, m, k_sh, true), idx, wts, w2, m, k_sh);
        ok &= check_rel_l2("qwen4 cached kquant", dout.download(), ref_out, 0.02);
    }
    return ok;
}

bool verify_qwen4_decode_grid(const GpuContext& ctx, Rng& rng, const ExpertMatrix& w13,
                              const ExpertMatrix& w2, weights::GateUpLayout layout,
                              std::initializer_list<int> sms_list, int tree_sms, bool tree_m8,
                              bool split_extra, double l2_bar, const char* tag) {
    constexpr moe::Shape k_q4 = nn::moe_shape(ModelConfig::qwen4_35b_a3b());
    const bool split = (layout == weights::GateUpLayout::split);
    const weights::Expert ex = make_expert_desc(w13, w2, layout);
    const weights::Expert ex_split = make_expert_desc(w13, w2, weights::GateUpLayout::split);
    bool ok = true;
    for (int sms : sms_list) {
        for (int m : {1, 2, 4, 8}) {
            gpu::Facts facts = ctx.facts;
            facts.sms = sms;
            const auto pol = nn::moe_policy(facts, ctx.paths);
            const auto x = randn_bf16(rng, sz(m, k_q4.hidden), 0.5);
            const auto idx = make_routing(rng, m, k_q4.top_k, k_e_alloc);
            const auto act2 = randn_bf16(rng, sz(m, k_q4.top_k, k_q4.inter), 0.5);
            const auto wts = rand_uniform_vec(rng, sz(m, k_q4.top_k), 0.2, 2.0);
            DeviceArray<uint16_t> dx(to_bf16(x)), dact(sz(m, k_q4.top_k, k_q4.inter)), dact2(to_bf16(act2));
            DeviceArray<int32_t> didx(idx);
            DeviceArray<float> dwts(wts), dout(sz(m, k_q4.hidden));
            MoeWs mws(pol, m, 0, k_q4);
            dact.poison_nan(ctx.stream.get());
            dout.poison_nan(ctx.stream.get());
            mws.scratch.poison(0xFF, ctx.stream.get());
            mws.counters.zero(ctx.stream.get());

            moe::up(dx.get(), m, didx.get(), ex, dact.get(), pol, ctx.stream.get(), k_q4);
            moe::down(dact2.get(), m, didx.get(), dwts.get(), ex, nullptr, nullptr, dout.get(),
                      nullptr, mws.view(), pol, ctx.stream.get(), k_q4);
            ctx.sync();

            const auto got_act = bf16_download(dact), got_out = dout.download();
            const bool exact_ref = (w13.fmt == weights::ExpertFormat::fp8_block) ||
                                   (w13.fmt == weights::ExpertFormat::nvfp4) || (m == 1);
            const auto ref_act = moe_up_ref(x, idx, w13, split, m, k_q4, false, exact_ref);
            const auto ref_act_ex = exact_ref ? ref_act : moe_up_ref(x, idx, w13, split, m, k_q4, false, true);
            const auto ref_out = moe_down_ref(act2, idx, wts, w2, m, k_q4, exact_ref, &got_out);
            const auto ref_out_ex = exact_ref ? ref_out : moe_down_ref(act2, idx, wts, w2, m, k_q4, true, &got_out);

            char what[96];
            std::snprintf(what, sizeof(what), "%s up M=%d sms=%d", tag, m, sms);
            ok &= OracleCheck{what, 1.0 / 64.0, 2e-3 + 2e-3 * rms(ref_act), 0.02}(got_act, ref_act);
            ok &= (rel_l2(got_act, ref_act_ex) <= l2_bar);
            std::snprintf(what, sizeof(what), "%s down M=%d sms=%d", tag, m, sms);
            ok &= OracleCheck{what, 1.0 / 64.0, 1e-4 + 2e-3 * rms(ref_out), 0.02}(got_out, ref_out);
            ok &= (rel_l2(got_out, ref_out_ex) <= l2_bar);

            if (sms == tree_sms && (m == 4 || (tree_m8 && m == 8))) {
                DeviceArray<uint8_t> dtmask(std::vector<uint8_t>(sz(m), 0x01u));
                DeviceArray<float> dout_tree(sz(m, k_q4.hidden));
                dout_tree.poison_nan(ctx.stream.get());
                moe::down_tree(dact2.get(), m, didx.get(), dwts.get(), ex, nullptr, nullptr,
                               dout_tree.get(), nullptr, dtmask.get(), mws.view(), pol, ctx.stream.get(), k_q4);
                ctx.sync();
                const auto gt = dout_tree.download();
                ok &= (std::memcmp(gt.data(), got_out.data(), got_out.size() * sizeof(float)) == 0);
            }
            if (sms == tree_sms && m == 4) {
                if (split_extra) {
                    DeviceArray<uint16_t> dact_sp(dact.count());
                    dact_sp.poison_nan(ctx.stream.get());
                    moe::up(dx.get(), m, didx.get(), ex_split, dact_sp.get(), pol, ctx.stream.get(), k_q4);
                    ctx.sync();
                    const auto gsp = bf16_download(dact_sp);
                    const auto rsp = moe_up_ref(x, idx, w13, true, m, k_q4, false, exact_ref);
                    ok &= OracleCheck{"qwen4_nvfp4 up/split M=4 sms=170", 1.0 / 64.0,
                                      2e-3 + 2e-3 * rms(rsp), 0.02}(gsp, rsp);
                    ok &= (rel_l2(gsp, moe_up_ref(x, idx, w13, true, m, k_q4, false, true)) <= l2_bar);
                }
                DeviceArray<uint16_t> dact_g(dact.count());
                DeviceArray<float> dout_g(dout.count());
                dact_g.poison_nan(ctx.stream.get());
                dout_g.poison_nan(ctx.stream.get());
                capture_and_run_once(ctx.stream.get(), [&] {
                    moe::up(dx.get(), m, didx.get(), ex, dact_g.get(), pol, ctx.stream.get(), k_q4);
                    moe::down(dact2.get(), m, didx.get(), dwts.get(), ex, nullptr, nullptr,
                              dout_g.get(), nullptr, mws.view(), pol, ctx.stream.get(), k_q4);
                });
                ok &= (dact_g.download() == dact.download() && dout_g.download() == got_out);
            }
        }
    }
    return ok;
}

bool test_fp8_block_suite(const GpuContext& ctx, Rng& rng) {
    constexpr moe::Shape k_q4 = nn::moe_shape(ModelConfig::qwen4_35b_a3b());
    const ExpertMatrix w13 = make_expert_matrix(rng, 2 * k_q4.inter, k_q4.hidden, weights::ExpertFormat::fp8_block, 0.01);
    const ExpertMatrix w2 = make_expert_matrix(rng, k_q4.hidden, k_q4.inter, weights::ExpertFormat::fp8_block, 0.01);
    bool ok = test_dequant(ctx, w13) && test_dequant(ctx, w2);

    {
        constexpr int k_r = 256, k_c = 256;
        std::vector<uint8_t> codes(sz(k_r, k_c));
        for (std::size_t i = 0; i < codes.size(); ++i) {
            const uint32_t idx = static_cast<uint32_t>(i % 254u);
            codes[i] = static_cast<uint8_t>(idx < 127u ? idx : (idx + 1u));
        }
        for (int r = 0; r < 128; ++r) for (int c = 0; c < 128; ++c) codes[sz(r, k_c) + sz(c)] = static_cast<uint8_t>(1u + ((r + c) % 7));
        const std::vector<float> scales{64.0f, 0.0f, -10.0f, 0.005126953125f};
        DeviceArray<uint8_t> d_c(codes);
        DeviceArray<float> d_s(scales);
        DeviceArray<int32_t> d_e(std::vector<int32_t>{0});
        DeviceArray<uint16_t> d_out(sz(k_r, k_c));
        d_out.poison_nan(ctx.stream.get());
        moe::dequant_experts(d_c.get(), d_s.get(), nullptr, d_e.get(), 1, k_r, k_c,
                             weights::ExpertFormat::fp8_block, d_out.get(), ctx.stream.get());
        ctx.sync();
        const auto got = bf16_download(d_out);
        std::size_t bad = 0;
        for (int r = 0; r < k_r; ++r) {
            for (int c = 0; c < k_c; ++c) {
                const float want = round_bf16_f32(fp8_e4m3_to_f32(codes[sz(r, k_c) + sz(c)]) *
                                                  scales[sz((r / 128) * 2 + (c / 128))]);
                bad += (got[sz(r, k_c) + sz(c)] != want);
            }
        }
        std::printf("%s dequant_experts fp8_block all-254+subnormal+zero: %zu mismatches\n",
                    bad == 0 ? "PASS" : "FAIL", bad);
        ok &= (bad == 0);
    }

    ok &= verify_qwen4_decode_grid(ctx, rng, w13, w2, weights::GateUpLayout::split, {82, 128, 188},
                                   188, true, false, 0.004, "fp8_block");

    {
        std::vector<uint8_t> sub_w13(sz(k_e_alloc, 2 * k_q4.inter, k_q4.hidden));
        for (std::size_t i = 0; i < sub_w13.size(); ++i) {
            const uint8_t mag = static_cast<uint8_t>(1u + (i % 7u));
            sub_w13[i] = ((i & 8u) != 0u) ? static_cast<uint8_t>(0x80u | mag) : mag;
        }
        ExpertMatrix sub_m{2 * k_q4.inter, k_q4.hidden, weights::ExpertFormat::fp8_block, {}, {}, {}, {}, {}, {}};
        sub_m.decoded.resize(sub_w13.size());
        for (std::size_t i = 0; i < sub_w13.size(); ++i) sub_m.decoded[i] = round_bf16_f32(fp8_e4m3_to_f32(sub_w13[i]) * 64.0f);
        sub_m.codes.emplace(sub_w13);
        sub_m.row_scales.emplace(std::vector<float>(sz(k_e_alloc, 2 * k_q4.inter / 128, k_q4.hidden / 128), 64.0f));
        const auto x = randn_bf16(rng, sz(k_q4.hidden), 0.5);
        const auto idx = make_routing(rng, 1, k_q4.top_k, k_e_alloc);
        DeviceArray<uint16_t> dx(to_bf16(x)), dact(sz(k_q4.top_k, k_q4.inter));
        DeviceArray<int32_t> didx(idx);
        dact.poison_nan(ctx.stream.get());
        moe::up(dx.get(), 1, didx.get(), make_expert_desc(sub_m, w2, weights::GateUpLayout::split),
                dact.get(), nn::moe_policy(ctx.facts, ctx.paths), ctx.stream.get(), k_q4);
        ctx.sync();
        const auto got = bf16_download(dact);
        const auto ref = moe_up_ref(x, idx, sub_m, true, 1, k_q4, false);
        const double l2 = rel_l2(got, ref), rr = rms_ratio(got, ref);
        const bool pass = (rr > 0.5 && std::isfinite(l2) && l2 <= 0.004);
        std::printf("%s fp8_block pure-subnormal M=1: rms_ratio=%.4f rel_l2=%.5f\n",
                    pass ? "PASS" : "FAIL", rr, l2);
        ok &= pass;
    }

    const auto pol = nn::moe_policy(ctx.facts, ctx.paths);
    const weights::Expert ex = make_expert_desc(w13, w2, weights::GateUpLayout::split);
    if (moe::wgemm_fp8_supported(weights::ExpertFormat::fp8_block, weights::GateUpLayout::split, true, pol, k_q4)) {
        for (int tokens : {16, 48, 128, 256, 512, 1024}) {
            PrefillSetup pf(ctx, rng, pol, k_q4, tokens, true, 0.5);
            DeviceArray<uint8_t> d_xq(sz(tokens, k_q4.hidden)), d_aq(sz(tokens, k_q4.top_k, k_q4.inter));
            DeviceArray<float> d_xs(sz(tokens)), d_as(sz(tokens, k_q4.top_k));
            moe::quantize_fp8(pf.d_x.get(), tokens, k_q4.hidden, d_xq.get(), d_xs.get(), ctx.stream.get());
            moe::wgemm_gate_up_fp8(ex, d_xq.get(), d_xs.get(), tokens, pf.work, pf.d_act.get(), pol, ctx.stream.get());
            moe::quantize_fp8(pf.d_act.get(), tokens * k_q4.top_k, k_q4.inter, d_aq.get(), d_as.get(), ctx.stream.get());
            moe::wgemm_down_fp8(ex, d_aq.get(), d_as.get(), tokens, pf.work, pf.d_down.get(), pol, ctx.stream.get());
            ctx.sync();
            const auto idx = pf.d_idx.download(), pos = pf.pos_of();
            const auto xq_h = d_xq.download(), aq_h = d_aq.download();
            const auto xs_h = d_xs.download(), as_h = d_as.download();
            const auto act_g = bf16_download(pf.d_act), dn_g = bf16_download(pf.d_down);
            std::vector<float> got_a, got_d;
            std::vector<double> ref_aq, ref_dq, ref_abf, ref_dbf;
            for (int t = 0; t < tokens; t += std::max(1, tokens / 16)) {
                for (int k = 0; k < k_q4.top_k; ++k) {
                    const int dst = t * k_q4.top_k + k, pp = pos[sz(dst)], e = idx[sz(dst)];
                    for (int i = 0; i < k_q4.inter; i += 17) {
                        const float* gr = &w13.decoded_exact[sz(e * 2 * k_q4.inter + i, k_q4.hidden)];
                        const float* ur = &w13.decoded_exact[sz(e * 2 * k_q4.inter + k_q4.inter + i, k_q4.hidden)];
                        double gq = 0, uq = 0, gbf = 0, ubf = 0;
                        for (int c = 0; c < k_q4.hidden; ++c) {
                            const double xvq = fp8_e4m3_to_f32(xq_h[sz(t, k_q4.hidden) + sz(c)]) * xs_h[sz(t)];
                            const double xvbf = pf.x[sz(t, k_q4.hidden) + sz(c)];
                            gq += gr[c] * xvq; uq += ur[c] * xvq; gbf += gr[c] * xvbf; ubf += ur[c] * xvbf;
                        }
                        ref_aq.push_back(act_ref(gq, uq, false));
                        ref_abf.push_back(act_ref(gbf, ubf, false));
                        got_a.push_back(act_g[sz(pp, k_q4.inter) + sz(i)]);
                    }
                    for (int n = 0; n < k_q4.hidden; n += 29) {
                        const float* dr = &w2.decoded_exact[sz(e * k_q4.hidden + n, k_q4.inter)];
                        double yq = 0, ybf = 0;
                        for (int c = 0; c < k_q4.inter; ++c) {
                            yq += dr[c] * (fp8_e4m3_to_f32(aq_h[sz(pp, k_q4.inter) + sz(c)]) * as_h[sz(pp)]);
                            ybf += dr[c] * act_g[sz(pp, k_q4.inter) + sz(c)];
                        }
                        ref_dq.push_back(yq); ref_dbf.push_back(ybf);
                        got_d.push_back(dn_g[sz(dst, k_q4.hidden) + sz(n)]);
                    }
                }
            }
            const double l2_aq = rel_l2(got_a, ref_aq), l2_dq = rel_l2(got_d, ref_dq),
                         l2_abf = rel_l2(got_a, ref_abf), l2_dbf = rel_l2(got_d, ref_dbf);
            const bool pass = l2_aq <= 0.005 && l2_dq <= 0.005 && l2_abf <= 0.05 && l2_dbf <= 0.04;
            std::printf("%s wgemm_fp8 fp8_block T=%d: q(up=%.5f dn=%.5f) bf(up=%.5f dn=%.5f)\n",
                        pass ? "PASS" : "FAIL", tokens, l2_aq, l2_dq, l2_abf, l2_dbf);
            ok &= pass;
        }
    }
    gpu::Facts no_fp8 = ctx.facts;
    no_fp8.has_fp8 = false;
    SEPPIA_TEST_CHECK(!moe::wgemm_fp8_supported(weights::ExpertFormat::fp8_block,
                                                weights::GateUpLayout::split, true,
                                                nn::moe_policy(no_fp8, ctx.paths), k_q4));
    ok &= verify_cached_eviction(ctx, rng, w13, w2, weights::GateUpLayout::split, k_q4, "fp8_block");
    return ok;
}

bool test_qwen4_nvfp4_suite(const GpuContext& ctx, Rng& rng) {
    constexpr moe::Shape k_q4 = nn::moe_shape(ModelConfig::qwen4_35b_a3b());
    const ExpertMatrix w13 = make_expert_matrix(rng, 2 * k_q4.inter, k_q4.hidden, weights::ExpertFormat::nvfp4, 0.03);
    const ExpertMatrix w2 = make_expert_matrix(rng, k_q4.hidden, k_q4.inter, weights::ExpertFormat::nvfp4, 0.03);
    bool ok = test_dequant(ctx, w13) && test_dequant(ctx, w2);
    ok &= verify_qwen4_decode_grid(ctx, rng, w13, w2, weights::GateUpLayout::interleaved,
                                   {82, 128, 170}, 170, false, true, 0.005, "qwen4_nvfp4");

    const auto pol = nn::moe_policy(ctx.facts, ctx.paths);
    const weights::Expert ex = make_expert_desc(w13, w2, weights::GateUpLayout::interleaved);
    if (ctx.facts.has_fp8) {
        SEPPIA_TEST_CHECK(moe::wgemm_fp8_supported(weights::ExpertFormat::nvfp4, weights::GateUpLayout::interleaved, true, pol, k_q4));
        SEPPIA_TEST_CHECK(moe::wgemm_fp8_supported(weights::ExpertFormat::nvfp4, weights::GateUpLayout::interleaved, false, pol, k_q4));
    }
    auto run_prefill_mode = [&](int tokens, int mode) {
        PrefillSetup pf(ctx, rng, pol, k_q4, tokens, true, 0.5);
        const char* tag = (mode == 0) ? "bf16" : (mode == 1 ? "fp8" : "int8");
        if (mode == 0) {
            moe::wgemm_gate_up(ex, pf.d_x.get(), tokens, pf.work, pf.d_act.get(), pol, ctx.stream.get());
            moe::wgemm_down(ex, pf.d_act.get(), tokens, pf.work, pf.d_down.get(), pol, ctx.stream.get());
        } else if (mode == 1) {
            DeviceArray<uint8_t> d_xq(sz(tokens, k_q4.hidden)), d_aq(sz(tokens, k_q4.top_k, k_q4.inter));
            DeviceArray<float> d_xs(sz(tokens)), d_as(sz(tokens, k_q4.top_k));
            moe::quantize_fp8(pf.d_x.get(), tokens, k_q4.hidden, d_xq.get(), d_xs.get(), ctx.stream.get());
            moe::wgemm_gate_up_fp8(ex, d_xq.get(), d_xs.get(), tokens, pf.work, pf.d_act.get(), pol, ctx.stream.get());
            moe::quantize_fp8(pf.d_act.get(), tokens * k_q4.top_k, k_q4.inter, d_aq.get(), d_as.get(), ctx.stream.get());
            moe::wgemm_down_fp8(ex, d_aq.get(), d_as.get(), tokens, pf.work, pf.d_down.get(), pol, ctx.stream.get());
        } else {
            DeviceArray<int8_t> d_xq(sz(tokens, k_q4.hidden)), d_aq(sz(tokens, k_q4.top_k, k_q4.inter));
            DeviceArray<float> d_xs(sz(tokens)), d_as(sz(tokens, k_q4.top_k));
            moe::quantize_int8(pf.d_x.get(), tokens, k_q4.hidden, d_xq.get(), d_xs.get(), ctx.stream.get());
            moe::wgemm_gate_up_int8(ex, d_xq.get(), d_xs.get(), tokens, pf.work, pf.d_act.get(), pol, ctx.stream.get());
            moe::quantize_int8(pf.d_act.get(), tokens * k_q4.top_k, k_q4.inter, d_aq.get(), d_as.get(), ctx.stream.get());
            moe::wgemm_down_int8(ex, d_aq.get(), d_as.get(), tokens, pf.work, pf.d_down.get(), pol, ctx.stream.get());
        }
        ctx.sync();
        const auto idx = pf.d_idx.download(), pos = pf.pos_of();
        const auto act_g = bf16_download(pf.d_act), dn_g = bf16_download(pf.d_down);
        std::vector<double> ref_a, ref_d;
        std::vector<float> got_a, got_d;
        for (int t = 0; t < tokens; t += std::max(1, tokens / 16)) {
            for (int k = 0; k < k_q4.top_k; ++k) {
                const int dst = t * k_q4.top_k + k, pp = pos[sz(dst)], e = idx[sz(dst)];
                for (int i = 0; i < k_q4.inter; i += 17) {
                    const float* gr = &w13.decoded_exact[sz(e * 2 * k_q4.inter + 2 * i, k_q4.hidden)];
                    const float* ur = &w13.decoded_exact[sz(e * 2 * k_q4.inter + 2 * i + 1, k_q4.hidden)];
                    double g = 0, u = 0;
                    for (int h = 0; h < k_q4.hidden; ++h) {
                        const double xv = pf.x[sz(t, k_q4.hidden) + sz(h)];
                        g += gr[h] * xv; u += ur[h] * xv;
                    }
                    ref_a.push_back(act_ref(g, u, false));
                    got_a.push_back(act_g[sz(pp, k_q4.inter) + sz(i)]);
                }
                for (int n = 0; n < k_q4.hidden; n += 29) {
                    const float* dr = &w2.decoded_exact[sz(e * k_q4.hidden + n, k_q4.inter)];
                    double y = 0;
                    for (int c = 0; c < k_q4.inter; ++c) y += dr[c] * act_g[sz(pp, k_q4.inter) + sz(c)];
                    ref_d.push_back(y);
                    got_d.push_back(dn_g[sz(dst, k_q4.hidden) + sz(n)]);
                }
            }
        }
        const double l2_a = rel_l2(got_a, ref_a), l2_d = rel_l2(got_d, ref_d);
        const double up_bar = (mode == 0) ? 0.008 : (mode == 1 ? 0.05 : 0.02);
        const double dn_bar = (mode == 0) ? 0.008 : (mode == 1 ? 0.04 : 0.02);
        const bool pass =
            std::isfinite(l2_a) && std::isfinite(l2_d) && l2_a <= up_bar && l2_d <= dn_bar;
        std::printf("%s qwen4_nvfp4 wgemm_%s T=%d: up=%.5f dn=%.5f (bar=%.3f/%.3f)\n",
                    pass ? "PASS" : "FAIL", tag, tokens, l2_a, l2_d, up_bar, dn_bar);
        ok &= pass;
    };
    for (int tokens : {64, 200, 600}) {
        run_prefill_mode(tokens, 0);
        if (moe::wgemm_fp8_supported(weights::ExpertFormat::nvfp4, weights::GateUpLayout::interleaved, true, pol, k_q4) &&
            moe::wgemm_fp8_supported(weights::ExpertFormat::nvfp4, weights::GateUpLayout::interleaved, false, pol, k_q4)) {
            run_prefill_mode(tokens, 1);
        }
        if (moe::wgemm_int8_supported(weights::ExpertFormat::nvfp4, weights::GateUpLayout::interleaved, true, pol, k_q4) &&
            moe::wgemm_int8_supported(weights::ExpertFormat::nvfp4, weights::GateUpLayout::interleaved, false, pol, k_q4)) {
            run_prefill_mode(tokens, 2);
        }
    }
    ok &= verify_cached_eviction(ctx, rng, w13, w2, weights::GateUpLayout::interleaved, k_q4, "qwen4_nvfp4");
    return ok;
}

std::vector<int32_t> make_routed_idx(int m, int topk, int experts, int target_unique, int base_offset) {
    std::vector<int32_t> pool(sz(target_unique)), idx(sz(m, topk), -1);
    for (int i = 0; i < target_unique; ++i) pool[sz(i)] = (base_offset + i) % experts;
    int cur = 0;
    for (int k = 0; k < topk; ++k) {
        for (int t = 0; t < m; ++t) {
            if (cur < target_unique) {
                idx[sz(t, topk) + sz(k)] = pool[sz(cur++)];
            } else {
                for (int j = 0; j < target_unique; ++j) {
                    const int cand = pool[sz((j + t * 3) % target_unique)];
                    bool dup = false;
                    for (int kk = 0; kk < k; ++kk) dup |= (idx[sz(t, topk) + sz(kk)] == cand);
                    if (!dup) { idx[sz(t, topk) + sz(k)] = cand; break; }
                }
            }
        }
    }
    return idx;
}

struct BenchExpert {
    DeviceArray<uint8_t> w13, w2, w13_sc, w2_sc;
    DeviceArray<float> w13_f, w2_f;
    weights::Expert desc{};
    std::size_t up_total_bytes = 0, dn_total_bytes = 0;

    BenchExpert(Stream s, const moe::Shape& sh, weights::ExpertFormat f_up, weights::ExpertFormat f_dn,
                weights::GateUpLayout layout, bool s8tc = false, uint8_t code_fill = 0x3c,
                uint8_t sc_fill = 0x3c)
        : w13(sz(sh.experts) * expert_code_bytes(f_up, 2 * sh.inter, sh.hidden)),
          w2(sz(sh.experts) * expert_code_bytes(f_dn, sh.hidden, sh.inter)),
          w13_sc(sz(sh.experts) * expert_scale_bytes(f_up, 2 * sh.inter, sh.hidden)),
          w2_sc(sz(sh.experts) * expert_scale_bytes(f_dn, sh.hidden, sh.inter)),
          w13_f(f_up == weights::ExpertFormat::nvfp4 ? std::vector<float>(sz(sh.experts), 0.01f) : std::vector<float>{}),
          w2_f(f_dn == weights::ExpertFormat::nvfp4 ? std::vector<float>(sz(sh.experts), 0.01f) : std::vector<float>{}),
          up_total_bytes(w13.bytes() + w13_sc.bytes()),
          dn_total_bytes(w2.bytes() + w2_sc.bytes()) {
        w13.poison(code_fill, s); w2.poison(code_fill, s);
        w13_sc.poison(sc_fill, s); w2_sc.poison(sc_fill, s);
        desc.w13 = w13.get();
        desc.w13_scale = w13_sc.count() ? w13_sc.get() : nullptr;
        desc.w13_factor = w13_f.count() ? w13_f.get() : nullptr;
        desc.w2 = w2.get();
        desc.w2_scale = w2_sc.count() ? w2_sc.get() : nullptr;
        desc.w2_factor = w2_f.count() ? w2_f.get() : nullptr;
        desc.w13_format = f_up;
        desc.w2_format = f_dn;
        desc.w13_layout = s8tc ? weights::ExpertLayout::s8tc_16x256 : weights::ExpertLayout::row_major;
        desc.w2_layout = s8tc ? weights::ExpertLayout::s8tc_16x256 : weights::ExpertLayout::row_major;
        desc.gate_up = layout;
    }
};

void run_moe_bench(const GpuContext& ctx) {
    constexpr std::size_t k_copy_bytes = 256ull << 20;
    constexpr double k_spec_gbps = 1008.0;
    DeviceArray<uint8_t> ca(k_copy_bytes), cb(k_copy_bytes);
    ca.poison(0x3c, ctx.stream.get()); cb.poison(0x3c, ctx.stream.get());
    const double d2d_us = bench_stream_avg_us(ctx.stream.get(), 20, 30, [&](int) {
        CUDA_CHECK(cudaMemcpyAsync(cb.get(), ca.get(), k_copy_bytes, cudaMemcpyDeviceToDevice, ctx.stream.get()));
    });
    const double d2d_gbps = (2.0 * static_cast<double>(k_copy_bytes)) / (d2d_us * 1e3);
    std::printf("HBM D2D peak (256MiB R+W): %.2f us -> %.1f GB/s (%.1f%% of %.0f GB/s spec)\n",
                d2d_us, d2d_gbps, 100.0 * d2d_gbps / k_spec_gbps, k_spec_gbps);
    std::printf("GPU facts: sms=%d sm=%d.%d\n\n%-32s | %8s | %9s | %7s | %7s | %9s | %9s\n",
                ctx.facts.sms, ctx.facts.cc_major, ctx.facts.cc_minor, "Kernel (clean cold-L2 pool)",
                "Graph us", "GraphGB/s", "%D2D", "%1008", "Strm GB/s", "Warm GB/s");

    auto report = [&](const char* name, std::size_t uniq_bytes, int n_slots, auto&& fn) {
        const double gu = bench_stream_avg_us(ctx.stream.get(), n_slots, n_slots * 4, [&](int it) { fn(it % n_slots); }, true);
        const double su = bench_stream_avg_us(ctx.stream.get(), n_slots, n_slots * 4, [&](int it) { fn(it % n_slots); }, false);
        const double wu = bench_stream_avg_us(ctx.stream.get(), 10, 40, [&](int) { fn(0); }, true);
        const double gg = static_cast<double>(uniq_bytes) / (gu * 1e3);
        std::printf("%-32s | %8.2f | %9.1f | %6.1f%% | %6.1f%% | %9.1f | %9.1f\n",
                    name, gu, gg, 100.0 * gg / d2d_gbps, 100.0 * gg / k_spec_gbps,
                    static_cast<double>(uniq_bytes) / (su * 1e3), static_cast<double>(uniq_bytes) / (wu * 1e3));
    };

    auto bench_pair = [&](const char* tag, const moe::Shape& sh, weights::ExpertFormat f_up,
                          weights::ExpertFormat f_dn, weights::GateUpLayout layout, int u8, bool s8tc = false) {
        const std::size_t e_up = expert_code_bytes(f_up, 2 * sh.inter, sh.hidden) + expert_scale_bytes(f_up, 2 * sh.inter, sh.hidden);
        const std::size_t e_dn = expert_code_bytes(f_dn, sh.hidden, sh.inter) + expert_scale_bytes(f_dn, sh.hidden, sh.inter);
        const std::size_t cold = std::max<std::size_t>(64ull << 20, 2 * ctx.facts.l2_bytes);
        const int copies = static_cast<int>(std::max<std::size_t>(1, (cold + sz(sh.experts) * e_dn - 1) / std::max<std::size_t>(1, sz(sh.experts) * e_dn)));
        std::vector<BenchExpert> pool;
        pool.reserve(sz(copies));
        for (int c = 0; c < copies; ++c) pool.emplace_back(ctx.stream.get(), sh, f_up, f_dn, layout, s8tc);

        const bool is_ink = (sh.hidden == 2304 && sh.inter == 1152 && sh.experts == 128);
        const std::vector<std::pair<int, int>> cases =
            is_ink ? std::vector<std::pair<int, int>>{{1, sh.top_k}, {2, 14}, {4, 24}, {6, 31}, {8, u8}}
                   : std::vector<std::pair<int, int>>{{1, sh.top_k}, {2, 14}, {4, 24}, {8, u8}};
        for (const auto& [m, u] : cases) {
            const int spc = std::max(1, sh.experts / u), total_slots = spc * copies;
            std::vector<DeviceArray<int32_t>> didx_pool;
            for (int s = 0; s < spc; ++s) didx_pool.emplace_back(make_routed_idx(m, sh.top_k, sh.experts, u, s * u));
            DeviceArray<uint16_t> dx(sz(m, sh.hidden)), dact(sz(m, sh.top_k, sh.inter));
            DeviceArray<float> dwts(std::vector<float>(sz(m, sh.top_k), 0.125f)), dout(sz(m, sh.hidden));
            dx.poison(0x3c, ctx.stream.get()); dact.poison(0x3c, ctx.stream.get());
            const auto pol = nn::moe_policy(ctx.facts, ctx.paths);
            MoeWs mws(pol, m, 0, sh);
            auto ws_v = mws.view();
            char label[64];
            std::snprintf(label, sizeof(label), "%s up M=%d (u=%d)", tag, m, u);
            report(label, sz(u) * e_up, total_slots, [&](int sl) {
                moe::up(dx.get(), m, didx_pool[sz(sl % spc)].get(), pool[sz(sl / spc)].desc,
                        dact.get(), pol, ctx.stream.get(), sh, nullptr, &ws_v);
            });
            std::snprintf(label, sizeof(label), "%s down M=%d (u=%d)", tag, m, u);
            report(label, sz(u) * e_dn, total_slots, [&](int sl) {
                moe::down(dact.get(), m, didx_pool[sz(sl % spc)].get(), dwts.get(),
                          pool[sz(sl / spc)].desc, nullptr, nullptr, dout.get(), nullptr, ws_v, pol, ctx.stream.get(), sh);
            });
            if (s8tc && m > 1 && moe::supports_fused_s8tc_decode(pool[0].desc, m, sh)) {
                DeviceArray<int32_t> dx_qs(sz(m, sh.hidden / 32) * 8u);
                DeviceArray<float> dx_ds(sz(m, sh.hidden / 32) * 2u);
                dx_qs.poison(0x11, ctx.stream.get()); dx_ds.poison(0x3c, ctx.stream.get());
                std::snprintf(label, sizeof(label), "%s fused M=%d (u=%d)", tag, m, u);
                report(label, sz(u) * (e_up + e_dn), total_slots, [&](int sl) {
                    moe::up_down_s8tc(dx.get(), m, didx_pool[sz(sl % spc)].get(), dwts.get(),
                                      pool[sz(sl / spc)].desc, nullptr, nullptr, dout.get(), nullptr,
                                      nullptr, ws_v, pol, ctx.stream.get(), sh);
                });
                std::snprintf(label, sizeof(label), "%s slots M=%d (u=%d)", tag, m, u);
                report(label, sz(u) * (e_up + e_dn), total_slots, [&](int sl) {
                    (void)moe::up_down_s8tc_slots(dx.get(), m, didx_pool[sz(sl % spc)].get(), dwts.get(),
                                                  pool[sz(sl / spc)].desc, ws_v, pol, ctx.stream.get(),
                                                  sh, nullptr, dx_qs.get(), dx_ds.get());
                });
            }
        }
    };
    constexpr moe::Shape k_q4 = nn::moe_shape(ModelConfig::qwen4_35b_a3b());
    using F = weights::ExpertFormat;
    using G = weights::GateUpLayout;
    bench_pair("Q4 S8TC u38", k_q4, F::iq4_xs, F::q4_k, G::split, 38, true);
    bench_pair("Q4 S8TC", k_q4, F::iq4_xs, F::q4_k, G::split, 54, true);
    bench_pair("Q2_K S8TC u38", k_q4, F::q2_k, F::q2_k, G::split, 38, true);
    bench_pair("Q2_K RowMajor u38", k_q4, F::q2_k, F::q2_k, G::split, 38, false);
    bench_pair("Q3_K S8TC u38", k_q4, F::q3_k, F::q3_k, G::split, 38, true);
    bench_pair("Q3_K RowMajor u38", k_q4, F::q3_k, F::q3_k, G::split, 38, false);
    bench_pair("Qwen4 NVFP4 u38", k_q4, F::nvfp4, F::nvfp4, G::interleaved, 38);
    bench_pair("Qwen4 FP8_BLK u38", k_q4, F::fp8_block, F::fp8_block, G::split, 38);
    bench_pair("Qwen4 IQ4_XS/Q4_K u38", k_q4, F::iq4_xs, F::q4_k, G::split, 38);
    bench_pair("Qwen4 IQ4_XS/Q4_K", k_q4, F::iq4_xs, F::q4_k, G::split, 54);
    bench_pair("Inkling NVFP4", moe::Shape{}, F::nvfp4, F::nvfp4, G::interleaved, 35);
    bench_pair("Inkling MXFP8", moe::Shape{}, F::mxfp8, F::mxfp8, G::interleaved, 35);
}

void run_wave4_bench(const GpuContext& ctx) {
    constexpr std::size_t k_copy_bytes = 256ull << 20;
    DeviceArray<uint8_t> ca(k_copy_bytes), cb(k_copy_bytes);
    ca.poison(0x3c, ctx.stream.get());
    cb.poison(0x3c, ctx.stream.get());
    const double d2d_us = bench_stream_avg_us(ctx.stream.get(), 20, 30, [&](int) {
        CUDA_CHECK(cudaMemcpyAsync(cb.get(), ca.get(), k_copy_bytes, cudaMemcpyDeviceToDevice,
                                   ctx.stream.get()));
    });
    const double d2d_gbps = (2.0 * static_cast<double>(k_copy_bytes)) / (d2d_us * 1e3);
    std::printf("HBM D2D peak (256MiB R+W): %.2f us -> %.1f GB/s (sms=%d sm=%d.%d)\n\n", d2d_us,
                d2d_gbps, ctx.facts.sms, ctx.facts.cc_major, ctx.facts.cc_minor);
    std::printf("%-34s | %8s | %9s | %7s\n", "Wave4 Cold-L2 Graph Bench", "Graph us", "GraphGB/s",
                "%D2D");

    auto report = [&](const char* name, std::size_t uniq_bytes, int n_slots, auto&& fn) {
        const double gu = bench_stream_avg_us(
            ctx.stream.get(), n_slots, n_slots * 4, [&](int it) { fn(it % n_slots); }, true);
        const double gg = static_cast<double>(uniq_bytes) / (gu * 1e3);
        std::printf("%-34s | %8.2f | %9.1f | %6.1f%%\n", name, gu, gg, 100.0 * gg / d2d_gbps);
    };

    constexpr moe::Shape k_q4 = nn::moe_shape(ModelConfig::qwen4_35b_a3b());
    using F = weights::ExpertFormat;
    using G = weights::GateUpLayout;
    const auto pol = nn::moe_policy(ctx.facts, ctx.paths);
    const std::size_t cold = std::max<std::size_t>(64ull << 20, 2 * ctx.facts.l2_bytes);

    auto bench_nv = [&](const char* tag, const moe::Shape& sh, G layout,
                        std::initializer_list<std::pair<int, int>> cases) {
        const std::size_t e_up = expert_code_bytes(F::nvfp4, 2 * sh.inter, sh.hidden) +
                                 expert_scale_bytes(F::nvfp4, 2 * sh.inter, sh.hidden);
        const std::size_t e_dn = expert_code_bytes(F::nvfp4, sh.hidden, sh.inter) +
                                 expert_scale_bytes(F::nvfp4, sh.hidden, sh.inter);
        const int copies = static_cast<int>(std::max<std::size_t>(
            1, (cold + sz(sh.experts) * e_dn - 1) / std::max<std::size_t>(1, sz(sh.experts) * e_dn)));
        std::vector<BenchExpert> pool;
        pool.reserve(sz(copies));
        for (int c = 0; c < copies; ++c) {
            pool.emplace_back(ctx.stream.get(), sh, F::nvfp4, F::nvfp4, layout, false);
        }
        for (const auto& [r, u] : cases) {
            const int spc = std::max(1, sh.experts / u);
            const int total_slots = spc * copies;
            std::vector<DeviceArray<int32_t>> didx_pool;
            for (int s = 0; s < spc; ++s) {
                didx_pool.emplace_back(make_routed_idx(r, sh.top_k, sh.experts, u, s * u));
            }
            DeviceArray<uint16_t> dx(sz(r, sh.hidden)), dact(sz(r, sh.top_k, sh.inter));
            DeviceArray<float> dwts(std::vector<float>(sz(r, sh.top_k), 0.125f)),
                dout(sz(r, sh.hidden));
            dx.poison(0x3c, ctx.stream.get());
            dact.poison(0x3c, ctx.stream.get());
            const auto wb = moe::workspace_bytes(pol, r, 0, sh);
            const std::size_t ws_bytes =
                std::max(wb.scratch_bytes, moe::nvfp4_bf16tc_scratch_bytes(r, sh));
            DeviceArray<uint8_t> dws(ws_bytes);
            DeviceArray<uint32_t> dcnt(std::max<std::size_t>(wb.counter_bytes / 4, 256u));
            dcnt.zero(ctx.stream.get());
            moe::Workspace ws{dws.get(), dws.bytes(), dcnt.get(), dcnt.bytes()};

            char label[64];
            std::snprintf(label, sizeof(label), "%s up R=%d (u=%d)", tag, r, u);
            report(label, sz(u) * e_up, total_slots, [&](int sl) {
                moe::up(dx.get(), r, didx_pool[sz(sl % spc)].get(), pool[sz(sl / spc)].desc,
                        dact.get(), pol, ctx.stream.get(), sh, nullptr, &ws);
            });
            std::snprintf(label, sizeof(label), "%s down R=%d (u=%d)", tag, r, u);
            report(label, sz(u) * e_dn, total_slots, [&](int sl) {
                moe::down(dact.get(), r, didx_pool[sz(sl % spc)].get(), dwts.get(),
                          pool[sz(sl / spc)].desc, nullptr, nullptr, dout.get(), nullptr, ws, pol,
                          ctx.stream.get(), sh);
            });
            std::snprintf(label, sizeof(label), "%s up+dn_slots R=%d (u=%d)", tag, r, u);
            report(label, sz(u) * (e_up + e_dn), total_slots, [&](int sl) {
                (void)moe::up_down_nvfp4_slots(dx.get(), r, didx_pool[sz(sl % spc)].get(),
                                               dwts.get(), pool[sz(sl / spc)].desc, ws, pol,
                                               ctx.stream.get(), sh);
            });
        }
    };

    bench_nv("Q4 NVFP4", k_q4, G::interleaved, {{1, 8}, {8, 38}, {20, 96}, {32, 136}});
    bench_nv("Q4 NVFP4(sp)", k_q4, G::split, {{1, 8}, {8, 38}, {20, 96}, {32, 136}});
    bench_nv("Ink2 NVFP4", moe::Shape{}, G::interleaved, {{1, 8}, {8, 35}});

    const std::size_t e_up_s8 = expert_code_bytes(F::iq4_xs, 2 * k_q4.inter, k_q4.hidden);
    const std::size_t e_dn_s8 = expert_code_bytes(F::q4_k, k_q4.hidden, k_q4.inter);
    const int copies_s8 = static_cast<int>(std::max<std::size_t>(
        1, (cold + sz(k_q4.experts) * e_dn_s8 - 1) /
               std::max<std::size_t>(1, sz(k_q4.experts) * e_dn_s8)));
    std::vector<BenchExpert> pool_s8;
    pool_s8.reserve(sz(copies_s8));
    for (int c = 0; c < copies_s8; ++c) {
        pool_s8.emplace_back(ctx.stream.get(), k_q4, F::iq4_xs, F::q4_k, G::split, true);
    }
    for (const auto& [r, u] : std::initializer_list<std::pair<int, int>>{
             {2, 14}, {4, 24}, {8, 38}, {20, 16}, {20, 96}, {32, 16}, {32, 136}}) {
        const int spc = std::max(1, k_q4.experts / u);
        const int total_slots = spc * copies_s8;
        std::vector<DeviceArray<int32_t>> didx_pool;
        for (int s = 0; s < spc; ++s) {
            didx_pool.emplace_back(make_routed_idx(r, k_q4.top_k, k_q4.experts, u, s * u));
        }
        DeviceArray<uint16_t> dx(sz(r, k_q4.hidden));
        DeviceArray<int32_t> dx_qs(sz(r, k_q4.hidden / 32) * 8u);
        DeviceArray<float> dx_ds(sz(r, k_q4.hidden / 32) * 2u);
        DeviceArray<float> dwts(std::vector<float>(sz(r, k_q4.top_k), 0.125f)),
            dout(sz(r, k_q4.hidden));
        dx.poison(0x3c, ctx.stream.get());
        dx_qs.poison(0x11, ctx.stream.get());
        dx_ds.poison(0x3c, ctx.stream.get());
        MoeWs mws(pol, r, 0, k_q4);
        auto ws_v = mws.view();
        char label[64];
        std::snprintf(label, sizeof(label), "Q4 S8TC slots(q8) R=%d (u=%d)", r, u);
        report(label, sz(u) * (e_up_s8 + e_dn_s8), total_slots, [&](int sl) {
            (void)moe::up_down_s8tc_slots(dx.get(), r, didx_pool[sz(sl % spc)].get(), dwts.get(),
                                          pool_s8[sz(sl / spc)].desc, ws_v, pol, ctx.stream.get(),
                                          k_q4, nullptr, dx_qs.get(), dx_ds.get());
        });
        std::snprintf(label, sizeof(label), "Q4 S8TC fused(bf16) R=%d (u=%d)", r, u);
        report(label, sz(u) * (e_up_s8 + e_dn_s8), total_slots, [&](int sl) {
            moe::up_down_s8tc(dx.get(), r, didx_pool[sz(sl % spc)].get(), dwts.get(),
                              pool_s8[sz(sl / spc)].desc, nullptr, nullptr, dout.get(), nullptr,
                              nullptr, ws_v, pol, ctx.stream.get(), k_q4);
        });
    }
}

void run_prefill_wgemm_bench(const GpuContext& ctx) {
    constexpr moe::Shape k_q4 = nn::moe_shape(ModelConfig::qwen4_35b_a3b()), k_i2{};
    const auto pol = nn::moe_policy(ctx.facts, ctx.paths);
    std::printf("%-28s | %9s | %9s | %8s | %8s | %7s | %7s\n", "prefill wgemm", "up us", "down us",
                "up TOPS", "dn TOPS", "up GB/s", "dn GB/s");

    auto bench_tokens = [&](const char* name, const moe::Shape& sh, std::size_t up_b, std::size_t dn_b,
                            std::initializer_list<int> tok_list, auto&& run_case) {
        Rng rng(4096);
        const std::vector<float> bias = randn(rng, sz(sh.experts), 0.7);
        for (int tokens : tok_list) {
            std::vector<float> logits(sz(tokens, sh.experts));
            for (std::size_t i = 0; i < logits.size(); ++i) logits[i] = static_cast<float>(rng.normal()) + bias[i % bias.size()];
            DeviceArray<float> d_logits(logits), d_wts(sz(tokens, sh.top_k));
            DeviceArray<int32_t> d_idx(sz(tokens, sh.top_k)), d_cnt(sz(sh.experts));
            DeviceArray<uint16_t> d_x(sz(tokens, sh.hidden)), d_act(sz(tokens, sh.top_k, sh.inter)),
                d_down(sz(tokens, sh.top_k, sh.hidden));
            d_x.poison(0x3c, ctx.stream.get());
            MoeWs ws(pol, 8, tokens, sh);
            const auto work = moe::bind_route_work(ws.view(), tokens, sh);
            moe::topk(d_logits.get(), nullptr, tokens, d_idx.get(), d_wts.get(), d_cnt.get(), ctx.stream.get(), sh, RouterScore::softmax);
            moe::route(d_idx.get(), tokens, work, ctx.stream.get());
            const auto [up_us, dn_us] = run_case(tokens, work, d_x, d_act, d_down);
            const double macs = static_cast<double>(tokens) * sh.top_k * 2.0 * sh.inter * sh.hidden;
            char label[64];
            std::snprintf(label, sizeof(label), "%s T=%d", name, tokens);
            std::printf("%-28s | %9.1f | %9.1f | %8.1f | %8.1f | %7.0f | %7.0f\n", label, up_us, dn_us,
                        2.0 * macs / (up_us * 1e6), macs / (dn_us * 1e6),
                        static_cast<double>(up_b + d_act.bytes()) / (up_us * 1e3),
                        static_cast<double>(dn_b + d_down.bytes()) / (dn_us * 1e3));
        }
    };

    enum class Kind { fp8, q8, nvfp4 };
    auto run_case = [&](const char* name, const moe::Shape& sh, weights::ExpertFormat f_up,
                        weights::ExpertFormat f_dn, weights::GateUpLayout lay, Kind kind,
                        std::initializer_list<int> tok_list) {
        if (kind == Kind::fp8 && (!moe::wgemm_fp8_supported(f_up, lay, true, pol, sh) ||
                                  !moe::wgemm_fp8_supported(f_dn, weights::GateUpLayout::interleaved, false, pol, sh))) return;
        if (kind == Kind::nvfp4 && (!moe::wgemm_nvfp4_supported(f_up, lay, true, pol, sh) ||
                                    !moe::wgemm_nvfp4_supported(f_dn, weights::GateUpLayout::interleaved, false, pol, sh))) return;
        BenchExpert be(ctx.stream.get(), sh, f_up, f_dn, lay, false,
                       kind == Kind::nvfp4 ? 0x22 : 0x3c, kind == Kind::nvfp4 ? 0x38 : 0x3c);
        const bool q8_up = kind == Kind::q8 && moe::wgemm_q8_supported(f_up, lay, true, pol, sh);
        const bool q8_dn = kind == Kind::q8 && moe::wgemm_q8_supported(f_dn, weights::GateUpLayout::interleaved, false, pol, sh);
        bench_tokens(name, sh, be.up_total_bytes, be.dn_total_bytes, tok_list,
                     [&](int tokens, const moe::RouteWork& work, const DeviceArray<uint16_t>& d_x,
                         DeviceArray<uint16_t>& d_act, DeviceArray<uint16_t>& d_down) {
                         if (kind == Kind::fp8) {
                             DeviceArray<uint8_t> dxq(sz(tokens, sh.hidden)), daq(sz(tokens, sh.top_k, sh.inter));
                             DeviceArray<float> dxs(sz(tokens)), das(sz(tokens, sh.top_k));
                             moe::quantize_fp8(d_x.get(), tokens, sh.hidden, dxq.get(), dxs.get(), ctx.stream.get());
                             moe::wgemm_gate_up_fp8(be.desc, dxq.get(), dxs.get(), tokens, work, d_act.get(), pol, ctx.stream.get());
                             moe::quantize_fp8(d_act.get(), tokens * sh.top_k, sh.inter, daq.get(), das.get(), ctx.stream.get());
                             return std::pair{
                                 bench_stream_avg_us(ctx.stream.get(), 3, 15, [&](int) { moe::wgemm_gate_up_fp8(be.desc, dxq.get(), dxs.get(), tokens, work, d_act.get(), pol, ctx.stream.get()); }, true),
                                 bench_stream_avg_us(ctx.stream.get(), 3, 15, [&](int) { moe::wgemm_down_fp8(be.desc, daq.get(), das.get(), tokens, work, d_down.get(), pol, ctx.stream.get()); }, true)};
                         }
                         if (kind == Kind::q8) {
                             DeviceArray<int8_t> dxi(sz(tokens, sh.hidden)), dai(sz(tokens, sh.top_k, sh.inter));
                             DeviceArray<float> dxds(sz(tokens, sh.hidden / 32) * 2), dads(sz(tokens, sh.top_k, sh.inter / 32) * 2);
                             if (q8_up) {
                                 moe::quantize_q8(d_x.get(), tokens, sh.hidden, dxi.get(), dxds.get(), ctx.stream.get());
                                 moe::wgemm_gate_up_q8(be.desc, dxi.get(), dxds.get(), tokens, work, d_act.get(), pol, ctx.stream.get());
                             } else moe::wgemm_gate_up(be.desc, d_x.get(), tokens, work, d_act.get(), pol, ctx.stream.get());
                             if (q8_dn) moe::quantize_q8(d_act.get(), tokens * sh.top_k, sh.inter, dai.get(), dads.get(), ctx.stream.get());
                             return std::pair{
                                 bench_stream_avg_us(ctx.stream.get(), 3, 15, [&](int) {
                                     if (q8_up) moe::wgemm_gate_up_q8(be.desc, dxi.get(), dxds.get(), tokens, work, d_act.get(), pol, ctx.stream.get());
                                     else moe::wgemm_gate_up(be.desc, d_x.get(), tokens, work, d_act.get(), pol, ctx.stream.get());
                                 }, true),
                                 bench_stream_avg_us(ctx.stream.get(), 3, 15, [&](int) {
                                     if (q8_dn) moe::wgemm_down_q8(be.desc, dai.get(), dads.get(), tokens, work, d_down.get(), pol, ctx.stream.get());
                                     else moe::wgemm_down(be.desc, d_act.get(), tokens, work, d_down.get(), pol, ctx.stream.get());
                                 }, true)};
                         }
                         DeviceArray<uint8_t> dxc(sz(tokens, sh.hidden / 2)), dxs(sz(tokens, sh.hidden / 16)),
                             dac(sz(tokens, sh.top_k, sh.inter / 2)), das(sz(tokens, sh.top_k, sh.inter / 16));
                         DeviceArray<float> dxf(sz(tokens)), daf(sz(tokens, sh.top_k));
                         moe::quantize_nvfp4(d_x.get(), tokens, sh.hidden, dxc.get(), dxs.get(), dxf.get(), ctx.stream.get());
                         moe::wgemm_gate_up_nvfp4(be.desc, dxc.get(), dxs.get(), dxf.get(), tokens, work, d_act.get(), pol, ctx.stream.get());
                         moe::quantize_nvfp4(d_act.get(), tokens * sh.top_k, sh.inter, dac.get(), das.get(), daf.get(), ctx.stream.get());
                         return std::pair{
                             bench_stream_avg_us(ctx.stream.get(), 3, 15, [&](int) { moe::wgemm_gate_up_nvfp4(be.desc, dxc.get(), dxs.get(), dxf.get(), tokens, work, d_act.get(), pol, ctx.stream.get()); }, true),
                             bench_stream_avg_us(ctx.stream.get(), 3, 15, [&](int) { moe::wgemm_down_nvfp4(be.desc, dac.get(), das.get(), daf.get(), tokens, work, d_down.get(), pol, ctx.stream.get()); }, true)};
                     });
    };
    using F = weights::ExpertFormat;
    using G = weights::GateUpLayout;
    run_case("qwen4 nvfp4 W4A4", k_q4, F::nvfp4, F::nvfp4, G::interleaved, Kind::nvfp4, {64, 256, 512, 1024, 4096});
    run_case("qwen4 nvfp4 W4A8", k_q4, F::nvfp4, F::nvfp4, G::interleaved, Kind::fp8, {64, 256, 512, 1024, 4096});
    run_case("inkling2 nvfp4 W4A4", k_i2, F::nvfp4, F::nvfp4, G::interleaved, Kind::nvfp4, {64, 256, 512, 1024, 4096});
    run_case("inkling2 nvfp4 W4A8", k_i2, F::nvfp4, F::nvfp4, G::interleaved, Kind::fp8, {64, 256, 512, 1024, 4096});
    run_case("qwen4 fp8_block", k_q4, F::fp8_block, F::fp8_block, G::split, Kind::fp8, {512, 2048, 4096});
    run_case("qwen4 q4_k/q6_k", k_q4, F::q4_k, F::q6_k, G::split, Kind::q8, {512, 2048, 4096});
    run_case("qwen4 q5_k/q5_k", k_q4, F::q5_k, F::q5_k, G::split, Kind::q8, {512, 2048, 4096});
    run_case("qwen4 iq4_xs/q4_k", k_q4, F::iq4_xs, F::q4_k, G::split, Kind::q8, {512, 2048, 4096});
    run_case("inkling2 mxfp8", k_i2, F::mxfp8, F::mxfp8, G::interleaved, Kind::fp8, {512, 2048});
}

bool test_arbitrary_route_topk_combine(const GpuContext& ctx, Rng& rng) {
    struct RouteCase { int hidden, experts, top_k, tokens; bool use_softmax; };
    bool ok = true;
    for (const RouteCase& tc : {RouteCase{1024, 8, 1, 32, true}, {1024, 16, 2, 48, false},
                                {1536, 32, 4, 64, true}, {3072, 64, 6, 64, false},
                                {1536, 512, 16, 32, true}}) {
        const moe::Shape sh{tc.hidden, 512, tc.experts, tc.top_k, false};
        const auto logits = randn(rng, sz(tc.tokens, tc.experts), 1.5);
        const auto bias = tc.use_softmax ? std::vector<float>(sz(tc.experts), 0.0f) : randn(rng, sz(tc.experts), 0.25);
        const auto down_f = randn_bf16(rng, sz(tc.tokens, tc.top_k, tc.hidden), 0.25);
        DeviceArray<float> d_logits(logits), d_bias(bias), d_wts(sz(tc.tokens, tc.top_k));
        DeviceArray<int32_t> d_idx(sz(tc.tokens, tc.top_k)), d_cnt(sz(tc.experts));
        DeviceArray<uint16_t> d_down(to_bf16(down_f)), d_out(sz(tc.tokens, tc.hidden));
        MoeWs ws(nn::moe_policy(ctx.facts, ctx.paths), 1, tc.tokens, sh);
        const auto work = moe::bind_route_work(ws.view(false), tc.tokens, sh);

        moe::topk(d_logits.get(), tc.use_softmax ? nullptr : d_bias.get(), tc.tokens, d_idx.get(),
                  d_wts.get(), d_cnt.get(), ctx.stream.get(), sh,
                  tc.use_softmax ? RouterScore::softmax : RouterScore::sigmoid);
        moe::route(d_idx.get(), tc.tokens, work, ctx.stream.get());
        moe::combine(d_down.get(), d_wts.get(), tc.tokens, d_out.get(), ctx.stream.get(), sh);
        ctx.sync();

        const auto got_idx = d_idx.download();
        const auto got_wts = d_wts.download();
        const auto got_out = bf16_download(d_out);
        std::vector<int32_t> ref_counts(sz(tc.experts), 0);
        bool topk_ok = true;
        for (int t = 0; t < tc.tokens; ++t) {
            std::vector<std::pair<double, int>> scored(sz(tc.experts));
            std::vector<double> probs(sz(tc.experts));
            if (tc.use_softmax) {
                double mx = -1e30, sum = 0.0;
                for (int e = 0; e < tc.experts; ++e) mx = std::max(mx, static_cast<double>(logits[sz(t, tc.experts) + sz(e)]));
                for (int e = 0; e < tc.experts; ++e) { probs[sz(e)] = std::exp(logits[sz(t, tc.experts) + sz(e)] - mx); sum += probs[sz(e)]; }
                for (int e = 0; e < tc.experts; ++e) { probs[sz(e)] /= sum; scored[sz(e)] = {probs[sz(e)], e}; }
            } else {
                for (int e = 0; e < tc.experts; ++e) {
                    probs[sz(e)] = sigmoid_f64(logits[sz(t, tc.experts) + sz(e)]);
                    scored[sz(e)] = {probs[sz(e)] + bias[sz(e)], e};
                }
            }
            std::stable_sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
                return a.first != b.first ? (a.first > b.first) : (a.second < b.second);
            });
            double psum = 0.0;
            for (int k = 0; k < tc.top_k; ++k) psum += probs[sz(scored[sz(k)].second)];
            const double scale = tc.use_softmax ? (1.0 / psum) : (static_cast<double>(tc.top_k) / (psum + 1e-20));
            for (int k = 0; k < tc.top_k; ++k) {
                const int slot = t * tc.top_k + k, we = scored[sz(k)].second;
                if (got_idx[sz(slot)] != we || std::abs(got_wts[sz(slot)] - probs[sz(we)] * scale) > 1e-4) topk_ok = false;
                ++ref_counts[sz(we)];
            }
        }
        const bool route_ok = verify_route_tiles(work, got_idx, tc.tokens, sh, &ref_counts);
        char label[96];
        std::snprintf(label, sizeof(label), "arb route/combine E=%d K=%d H=%d %s", tc.experts,
                      tc.top_k, tc.hidden, tc.use_softmax ? "softmax" : "sigmoid");
        const bool comb_ok = OracleCheck{label, 0.0, 0.0, 0.0}(got_out, moe_combine_ref(down_f, got_wts, tc.tokens, sh));
        std::printf("%s %s (topk=%d route=%d combine=%d)\n",
                    (topk_ok && route_ok && comb_ok) ? "PASS" : "FAIL", label, int(topk_ok), int(route_ok), int(comb_ok));
        ok &= topk_ok && route_ok && comb_ok;
    }
    return ok;
}

bool test_topk_nonfinite(const GpuContext& ctx) {
    struct Case { int experts, top_k; bool use_softmax; };
    const float qnan = std::numeric_limits<float>::quiet_NaN(),
                pinf = std::numeric_limits<float>::infinity(), ninf = -pinf;
    bool ok = true;
    for (const Case& tc : {Case{128, 8, true}, {128, 12, true}, {320, 8, true}, {128, 8, false}, {320, 8, false}}) {
        constexpr int tokens = 5;
        const moe::Shape sh{64, 64, tc.experts, tc.top_k, false};
        std::vector<float> logits(sz(tokens, tc.experts), 0.0f);
        for (int e = 0; e < tc.experts; ++e) {
            logits[sz(0, tc.experts) + sz(e)] = qnan;
            logits[sz(1, tc.experts) + sz(e)] = pinf;
            logits[sz(2, tc.experts) + sz(e)] = ninf;
            logits[sz(3, tc.experts) + sz(e)] = (e == 0) ? qnan : static_cast<float>(e % 7);
            logits[sz(4, tc.experts) + sz(e)] = (e == 0) ? pinf : static_cast<float>(e % 7);
        }
        DeviceArray<float> d_logits(logits), d_wts(sz(tokens, tc.top_k));
        DeviceArray<int32_t> d_idx(sz(tokens, tc.top_k)), d_cnt(sz(tc.experts));
        MoeWs ws(nn::moe_policy(ctx.facts, ctx.paths), 1, tokens, sh);
        const auto work = moe::bind_route_work(ws.view(false), tokens, sh);
        moe::topk(d_logits.get(), nullptr, tokens, d_idx.get(), d_wts.get(), d_cnt.get(),
                  ctx.stream.get(), sh,
                  tc.use_softmax ? RouterScore::softmax : RouterScore::sigmoid);
        moe::route(d_idx.get(), tokens, work, ctx.stream.get());
        SEPPIA_TEST_EQ(cudaStreamSynchronize(ctx.stream.get()), cudaSuccess);

        const auto gi = d_idx.download(), gc = d_cnt.download();
        const auto gw = d_wts.download();
        std::vector<int32_t> exp_cnt(sz(tc.experts), 0);
        bool case_ok = true;
        for (int t = 0; t < tokens; ++t) {
            std::vector<uint8_t> seen(sz(tc.experts), 0);
            for (int k = 0; k < tc.top_k; ++k) {
                const std::size_t off = sz(t, tc.top_k) + sz(k);
                const int32_t id = gi[off];
                if (id < 0 || id >= tc.experts || seen[sz(id)] != 0) case_ok = false;
                else { seen[sz(id)] = 1; ++exp_cnt[sz(id)]; }
                if (!std::isfinite(gw[off]) || gw[off] < 0.0f) case_ok = false;
            }
        }
        case_ok &= (gc == exp_cnt);
        std::printf("%s topk nonfinite E=%d K=%d %s\n", case_ok ? "PASS" : "FAIL", tc.experts,
                    tc.top_k, tc.use_softmax ? "softmax" : "sigmoid");
        ok &= case_ok;
    }
    return ok;
}

bool test_arbitrary_decode(const GpuContext& ctx, Rng& rng, const moe::Shape& sh,
                           const ExpertMatrix& w13, const ExpertMatrix& w2,
                           weights::GateUpLayout layout, int m, bool test_conv = false) {
    const auto x = randn_bf16(rng, sz(m, sh.hidden), 0.5);
    const auto idx = make_routing(rng, m, sh.top_k, std::min(k_e_alloc, sh.experts));
    std::vector<float> wts = rand_uniform_vec(rng, sz(m, sh.top_k), 0.2, 1.0);
    for (int mi = 0; mi < m; ++mi) {
        double s = 0.0;
        for (int k = 0; k < sh.top_k; ++k) s += wts[sz(mi, sh.top_k) + sz(k)];
        for (int k = 0; k < sh.top_k; ++k) wts[sz(mi, sh.top_k) + sz(k)] = static_cast<float>(wts[sz(mi, sh.top_k) + sz(k)] / s);
    }
    const weights::Expert ex = make_expert_desc(w13, w2, layout);
    const auto pol = nn::moe_policy(ctx.facts, ctx.paths);
    DeviceArray<uint16_t> dx(to_bf16(x)), dact(sz(m, sh.top_k, sh.inter));
    DeviceArray<int32_t> didx(idx);
    DeviceArray<float> dwts(wts), dout(sz(m, sh.hidden));
    moe::Workspace ws{};
    moe::up(dx.get(), m, didx.get(), ex, dact.get(), pol, ctx.stream.get(), sh);
    moe::down(dact.get(), m, didx.get(), dwts.get(), ex, nullptr, nullptr, dout.get(), nullptr, ws,
              pol, ctx.stream.get(), sh);
    ctx.sync();
    const auto got_act = bf16_download(dact), got_out = dout.download();
    const bool split = (layout == weights::GateUpLayout::split);
    const auto fn13 = weights::name_of(w13.fmt), fn2 = weights::name_of(w2.fmt);
    char lbl_up[128], lbl_dn[128];
    std::snprintf(lbl_up, sizeof(lbl_up), "arb up H%d/I%d/E%d/K%d %.*s/%s M=%d", sh.hidden, sh.inter,
                  sh.experts, sh.top_k, static_cast<int>(fn13.size()), fn13.data(), split ? "split" : "inter", m);
    std::snprintf(lbl_dn, sizeof(lbl_dn), "arb down H%d/I%d/E%d/K%d %.*s M=%d", sh.hidden, sh.inter,
                  sh.experts, sh.top_k, static_cast<int>(fn2.size()), fn2.data(), m);
    const bool exact_up = (w13.fmt == weights::ExpertFormat::nvfp4);
    const bool exact_dn = (w2.fmt == weights::ExpertFormat::nvfp4);
    bool ok = OracleCheck{lbl_up, 2e-2, 5e-2, 1.0}(got_act, moe_up_ref(x, idx, w13, split, m, sh, true, exact_up)) &&
              OracleCheck{lbl_dn, 2e-2, 5e-2, 1.0}(got_out, moe_down_ref(got_act, idx, wts, w2, m, sh, exact_dn));
    if (test_conv && m == 4) {
        const auto cw = randn(rng, sz(sh.hidden, 4), 0.25), cst = randn(rng, sz(3, sh.hidden), 0.5);
        DeviceArray<float> dcw(cw), dcst(cst), dhist(sz(m, sh.hidden)), dout_c(sz(m, sh.hidden));
        moe::down(dact.get(), m, didx.get(), dwts.get(), ex, dcw.get(), dcst.get(), dout_c.get(),
                  dhist.get(), ws, pol, ctx.stream.get(), sh);
        ctx.sync();
        std::vector<double> ref_co, ref_cs;
        conv4_ref(dhist.download(), cst, cw, m, sh.hidden, ref_co, ref_cs);
        ok &= OracleCheck{"arb down conv_out", 1e-4, 1e-4, 1.0}(dout_c.download(), ref_co);
        ok &= OracleCheck{"arb down conv_state", 0.0, 0.0, 0.0}(dcst.download(), ref_cs);
    }
    return ok;
}

bool test_arbitrary_prefill(const GpuContext& ctx, Rng& rng, const moe::Shape& sh,
                            const ExpertMatrix& w13, const ExpertMatrix& w2,
                            weights::GateUpLayout layout, int tokens) {
    const auto pol = nn::moe_policy(ctx.facts, ctx.paths);
    PrefillSetup pf(ctx, rng, pol, sh, tokens, true, 0.5, false, -100.0f, false);
    const weights::Expert ex = make_expert_desc(w13, w2, layout);
    moe::wgemm_gate_up(ex, pf.d_x.get(), tokens, pf.work, pf.d_act.get(), pol, ctx.stream.get());
    moe::wgemm_down(ex, pf.d_act.get(), tokens, pf.work, pf.d_down.get(), pol, ctx.stream.get());
    moe::combine(pf.d_down.get(), pf.d_wts.get(), tokens, pf.d_out.get(), ctx.stream.get(), sh);
    ctx.sync();

    const auto got_idx = pf.d_idx.download();
    const auto got_wts = pf.d_wts.download();
    const bool split = (layout == weights::GateUpLayout::split);
    const auto ref_out = moe_down_ref(moe_up_ref(pf.x, got_idx, w13, split, tokens, sh, true),
                                      got_idx, got_wts, w2, tokens, sh);
    const auto fn13 = weights::name_of(w13.fmt);
    char lbl[128];
    std::snprintf(lbl, sizeof(lbl), "arb prefill(bf16) H%d/I%d/E%d/K%d %.*s/%s T=%d", sh.hidden,
                  sh.inter, sh.experts, sh.top_k, static_cast<int>(fn13.size()), fn13.data(),
                  split ? "split" : "inter", tokens);
    bool ok = check_rel_l2(lbl, bf16_download(pf.d_out), ref_out, 0.006);

    auto run_8bit = [&](auto q_tag, const char* qname, double bar, auto quant_fn, auto up_fn, auto dn_fn) {
        using QT = decltype(q_tag);
        DeviceArray<QT> d_xq(sz(tokens, sh.hidden)), d_aq(sz(tokens, sh.top_k, sh.inter));
        DeviceArray<float> d_xs(sz(tokens)), d_as(sz(tokens, sh.top_k));
        DeviceArray<uint16_t> d_a8(sz(tokens, sh.top_k, sh.inter)), d_d8(sz(tokens, sh.top_k, sh.hidden)),
            d_o8(sz(tokens, sh.hidden));
        quant_fn(pf.d_x.get(), tokens, sh.hidden, d_xq.get(), d_xs.get(), ctx.stream.get());
        up_fn(ex, d_xq.get(), d_xs.get(), tokens, pf.work, d_a8.get(), pol, ctx.stream.get());
        quant_fn(d_a8.get(), tokens * sh.top_k, sh.inter, d_aq.get(), d_as.get(), ctx.stream.get());
        dn_fn(ex, d_aq.get(), d_as.get(), tokens, pf.work, d_d8.get(), pol, ctx.stream.get());
        moe::combine(d_d8.get(), pf.d_wts.get(), tokens, d_o8.get(), ctx.stream.get(), sh);
        ctx.sync();
        std::snprintf(lbl, sizeof(lbl), "arb prefill(%s) H%d/I%d/E%d/K%d %.*s T=%d", qname,
                      sh.hidden, sh.inter, sh.experts, sh.top_k, static_cast<int>(fn13.size()), fn13.data(), tokens);
        ok &= check_rel_l2(lbl, bf16_download(d_o8), ref_out, bar);
    };
    if (moe::wgemm_fp8_supported(w13.fmt, layout, true, pol, sh) &&
        moe::wgemm_fp8_supported(w2.fmt, weights::GateUpLayout::interleaved, false, pol, sh)) {
        run_8bit(uint8_t{}, "fp8", 0.065, moe::quantize_fp8, moe::wgemm_gate_up_fp8, moe::wgemm_down_fp8);
    }
    if (moe::wgemm_int8_supported(w13.fmt, layout, true, pol, sh) &&
        moe::wgemm_int8_supported(w2.fmt, weights::GateUpLayout::interleaved, false, pol, sh)) {
        run_8bit(int8_t{}, "int8", 0.035, moe::quantize_int8, moe::wgemm_gate_up_int8, moe::wgemm_down_int8);
    }
    return ok;
}

bool test_moe_s8tc_suite(const GpuContext& ctx, Rng& rng) {
    bool ok = true;
    const Stream stream = ctx.stream.get();
    const moe::LaunchPolicy pol = nn::moe_policy(ctx.facts);

    auto repack_exact = [&](const ExpertMatrix& src) -> DeviceArray<uint8_t> {
        std::vector<uint8_t> host_buf = src.codes->download();
        DeviceArray<uint8_t> dev_buf(host_buf);
        weights::repack_moe_s8tc_host_inplace(host_buf.data(), k_e_alloc, src.rows, src.cols, src.fmt);
        moe::repack_s8tc_inplace(dev_buf.get(), k_e_alloc, src.rows, src.cols, src.fmt, stream);
        ctx.sync();
        const auto gpu_buf = dev_buf.download();
        const bool same = host_buf == gpu_buf;
        const auto fn = weights::name_of(src.fmt);
        std::printf("%s s8tc repack CPU==GPU %.*s [%d, %d]\n", same ? "PASS" : "FAIL",
                    static_cast<int>(fn.size()), fn.data(), src.rows, src.cols);
        ok &= same;
        return dev_buf;
    };

    auto verify_dequant = [&](const ExpertMatrix& src, const DeviceArray<uint8_t>& packed) {
        const std::vector<int32_t> exs = {k_e_alloc - 1, 0, 3};
        DeviceArray<int32_t> de(exs);
        DeviceArray<uint16_t> o_row(exs.size() * sz(src.rows, src.cols)), o_s8(o_row.count());
        moe::dequant_experts(src.codes->get(), nullptr, nullptr, de.get(), static_cast<int>(exs.size()),
                             src.rows, src.cols, src.fmt, o_row.get(), stream, weights::ExpertLayout::row_major);
        moe::dequant_experts(packed.get(), nullptr, nullptr, de.get(), static_cast<int>(exs.size()),
                             src.rows, src.cols, src.fmt, o_s8.get(), stream, weights::ExpertLayout::s8tc_16x256);
        ctx.sync();
        const bool same = (o_row.download() == o_s8.download());
        const auto fn = weights::name_of(src.fmt);
        std::printf("%s s8tc dequant_experts %.*s [%d, %d]\n", same ? "PASS" : "FAIL",
                    static_cast<int>(fn.size()), fn.data(), src.rows, src.cols);
        ok &= same;
    };

    auto make_s8_ex = [&](const ExpertMatrix& w13, const DeviceArray<uint8_t>* w13_p,
                          const ExpertMatrix& w2, const DeviceArray<uint8_t>* w2_p, weights::GateUpLayout gu) {
        weights::Expert ex = make_expert_desc(w13, w2, gu);
        if (w13_p) { ex.w13 = w13_p->get(); ex.w13_layout = weights::ExpertLayout::s8tc_16x256; }
        if (w2_p) { ex.w2 = w2_p->get(); ex.w2_layout = weights::ExpertLayout::s8tc_16x256; }
        return ex;
    };
    auto make_deltas = [&](std::size_t cnt, bool enable) {
        std::vector<float2> d(enable ? cnt : 1u);
        if (enable) for (float2& v : d) v = make_float2(static_cast<float>(rng.uniform(-0.08, 0.08)), static_cast<float>(rng.uniform(-0.08, 0.08)));
        return d;
    };
    auto make_conv_tree = [&](const moe::Shape& sh, int m, bool with_conv, bool with_tree,
                              std::vector<float>& cw, std::vector<float>& cs0, std::vector<uint8_t>& tree) {
        cw = with_conv ? rand_uniform_vec(rng, sz(sh.hidden, 4), -0.15, 0.15) : std::vector<float>(sz(sh.hidden, 4), 0.0f);
        cs0 = with_conv ? rand_uniform_vec(rng, sz(sh.hidden, 3), -0.2, 0.2) : std::vector<float>(sz(sh.hidden, 3), 0.0f);
        tree.assign(sz(m), 0u);
        if (with_tree) for (int t = 1; t < m; ++t) tree[sz(t)] = static_cast<uint8_t>((1u << t) - 1u);
    };

    auto compare_decode = [&](const moe::Shape& sh, const ExpertMatrix& w13, const DeviceArray<uint8_t>& w13_p,
                              const ExpertMatrix& w2, const DeviceArray<uint8_t>* w2_p,
                              weights::GateUpLayout gu, int m, bool with_conv, bool with_tree, bool no_sp) {
        std::vector<float> cw, cs0;
        std::vector<uint8_t> tree;
        make_conv_tree(sh, m, with_conv, with_tree, cw, cs0, tree);
        DeviceArray<uint16_t> dx(to_bf16(randn_bf16(rng, sz(m, sh.hidden), 1.0)));
        DeviceArray<int32_t> didx(make_routing(rng, m, sh.top_k, k_e_alloc));
        DeviceArray<float> dwts(rand_uniform_vec(rng, sz(m, sh.top_k), 0.05, 0.25)), dcw(cw);
        DeviceArray<uint8_t> dtree(tree);
        auto run_one = [&](bool use_s8, std::vector<float>& ao, std::vector<float>& dn, std::vector<float>& hi) {
            const weights::Expert ex = make_s8_ex(w13, use_s8 ? &w13_p : nullptr, w2, use_s8 ? w2_p : nullptr, gu);
            MoeWs ws(pol, m, 0, sh);
            ws.counters.zero(stream);
            auto ws_v = ws.view(!no_sp);
            DeviceArray<uint16_t> dact(sz(m, sh.top_k, sh.inter));
            DeviceArray<float> dout(sz(m, sh.hidden)), dcs(cs0), dhist(sz(m, sh.hidden));
            moe::up(dx.get(), m, didx.get(), ex, dact.get(), pol, stream, sh, nullptr, &ws_v);
            const float* cwp = with_conv ? dcw.get() : nullptr;
            float *csp = with_conv ? dcs.get() : nullptr, *hip = with_conv ? dhist.get() : nullptr;
            if (with_tree && m > 1) moe::down_tree(dact.get(), m, didx.get(), dwts.get(), ex, cwp, csp, dout.get(), hip, dtree.get(), ws_v, pol, stream, sh);
            else moe::down(dact.get(), m, didx.get(), dwts.get(), ex, cwp, csp, dout.get(), hip, ws_v, pol, stream, sh);
            ctx.sync();
            ao = bf16_download(dact); dn = dout.download(); if (with_conv) hi = dhist.download();
        };
        std::vector<float> ar, dr, hr, ag, dg, hg;
        run_one(false, ar, dr, hr); run_one(true, ag, dg, hg);
        const double ue = rel_l2(ag, to_f64_vec(ar)), de = rel_l2(dg, to_f64_vec(dr)),
                     he = with_conv ? rel_l2(hg, to_f64_vec(hr)) : 0.0;
        const bool is_lowbit_k =
            (w13.fmt == weights::ExpertFormat::q2_k || w2.fmt == weights::ExpertFormat::q2_k);
        const double bar = is_lowbit_k ? 0.06 : 0.035;
        const bool pass = ue < bar && de < bar && he < bar;
        const auto fn13 = weights::name_of(w13.fmt), fn2 = weights::name_of(w2.fmt);
        std::printf("%s s8tc decode %.*s/%.*s H=%d I=%d m=%d conv=%d tree=%d no_sp=%d: up=%.4f dn=%.4f\n",
                    pass ? "PASS" : "FAIL", static_cast<int>(fn13.size()), fn13.data(),
                    static_cast<int>(fn2.size()), fn2.data(), sh.hidden, sh.inter, m,
                    int(with_conv), int(with_tree), int(no_sp), ue, de);
        ok &= pass;
    };

    auto compare_prefill = [&](const moe::Shape& sh, const ExpertMatrix& w13, const DeviceArray<uint8_t>& w13_p,
                               const ExpertMatrix& w2, const DeviceArray<uint8_t>& w2_p,
                               weights::GateUpLayout gu, int tokens, bool bf16_delta) {
        DeviceArray<uint16_t> dx(to_bf16(randn_bf16(rng, sz(tokens, sh.hidden), 1.0)));
        DeviceArray<int32_t> didx(make_routing(rng, tokens, sh.top_k, k_e_alloc));
        DeviceArray<float2> ddelta(make_deltas(sz(tokens, sh.top_k, sh.inter), bf16_delta));
        DeviceArray<uint8_t> dws(moe::route_scratch_bytes(tokens, sh));
        const auto work = moe::bind_route_work({dws.get(), dws.bytes()}, tokens, sh);
        moe::route(didx.get(), tokens, work, stream);
        auto run_one = [&](bool use_s8, std::vector<float>& ao, std::vector<float>& dn) {
            const weights::Expert ex = make_s8_ex(w13, use_s8 ? &w13_p : nullptr, w2, use_s8 ? &w2_p : nullptr, gu);
            DeviceArray<uint16_t> dact(sz(tokens, sh.top_k, sh.inter)), ddn(sz(tokens, sh.top_k, sh.hidden));
            if (bf16_delta) {
                moe::wgemm_gate_up(ex, dx.get(), tokens, work, dact.get(), pol, stream, ddelta.get());
                moe::wgemm_down(ex, dact.get(), tokens, work, ddn.get(), pol, stream);
            } else {
                const int pairs = tokens * sh.top_k;
                DeviceArray<int8_t> dxi(sz(tokens, sh.hidden)), dai(sz(pairs, sh.inter));
                DeviceArray<float> dxds(sz(tokens, sh.hidden / 32) * 2), dads(sz(pairs, sh.inter / 32) * 2);
                moe::quantize_q8(dx.get(), tokens, sh.hidden, dxi.get(), dxds.get(), stream);
                moe::wgemm_gate_up_q8(ex, dxi.get(), dxds.get(), tokens, work, dact.get(), pol, stream);
                moe::quantize_q8(dact.get(), pairs, sh.inter, dai.get(), dads.get(), stream);
                moe::wgemm_down_q8(ex, dai.get(), dads.get(), tokens, work, ddn.get(), pol, stream);
            }
            ctx.sync();
            ao = bf16_download(dact); dn = bf16_download(ddn);
        };
        std::vector<float> ar, dr, ag, dg;
        run_one(false, ar, dr); run_one(true, ag, dg);
        const double um = max_abs(ag, to_f64_vec(ar)), dm = max_abs(dg, to_f64_vec(dr));
        const bool pass = um <= 1e-2 && dm <= 1e-2;
        std::printf("%s s8tc prefill_%s T=%d: up_max=%.5f dn_max=%.5f\n", pass ? "PASS" : "FAIL",
                    bf16_delta ? "bf16_delta" : "q8", tokens, um, dm);
        ok &= pass;
    };

    auto verify_fused = [&](const moe::Shape& sh, const ExpertMatrix& w13, const DeviceArray<uint8_t>& w13_p,
                            const ExpertMatrix& w2, const DeviceArray<uint8_t>& w2_p, weights::GateUpLayout gu,
                            int m, bool with_conv, bool with_tree, bool with_delta, bool test_graph) {
        const auto x = randn_bf16(rng, sz(m, sh.hidden), 1.0);
        std::vector<float> cw, cs0;
        std::vector<uint8_t> tree;
        make_conv_tree(sh, m, with_conv, with_tree, cw, cs0, tree);
        DeviceArray<uint16_t> dx(to_bf16(x));
        DeviceArray<int32_t> didx(make_routing(rng, m, sh.top_k, k_e_alloc));
        DeviceArray<float> dwts(rand_uniform_vec(rng, sz(m, sh.top_k), 0.05, 0.25)), dcw(cw);
        DeviceArray<uint8_t> dtree(tree);
        DeviceArray<float2> ddelta(make_deltas(sz(m, sh.top_k, sh.inter), with_delta));
        const weights::Expert ex = make_s8_ex(w13, &w13_p, w2, &w2_p, gu);
        MoeWs ws(pol, m, 0, sh);
        ws.counters.zero(stream);
        auto ws_v = ws.view();

        DeviceArray<uint16_t> dact_r(sz(m, sh.top_k, sh.inter));
        DeviceArray<float> dout_r(sz(m, sh.hidden)), dcs_r(cs0), dhist_r(sz(m, sh.hidden)),
            dout_f(sz(m, sh.hidden)), dcs_f(cs0), dhist_f(sz(m, sh.hidden));
        const float* cwp = with_conv ? dcw.get() : nullptr;
        const float2* dgp = with_delta ? ddelta.get() : nullptr;
        moe::up(dx.get(), m, didx.get(), ex, dact_r.get(), pol, stream, sh, dgp, &ws_v);
        if (with_tree && m > 1) moe::down_tree(dact_r.get(), m, didx.get(), dwts.get(), ex, cwp, with_conv ? dcs_r.get() : nullptr, dout_r.get(), with_conv ? dhist_r.get() : nullptr, dtree.get(), ws_v, pol, stream, sh);
        else moe::down(dact_r.get(), m, didx.get(), dwts.get(), ex, cwp, with_conv ? dcs_r.get() : nullptr, dout_r.get(), with_conv ? dhist_r.get() : nullptr, ws_v, pol, stream, sh);

        auto launch_f = [&] {
            moe::up_down_s8tc(dx.get(), m, didx.get(), dwts.get(), ex, cwp,
                              with_conv ? dcs_f.get() : nullptr, dout_f.get(),
                              with_conv ? dhist_f.get() : nullptr, with_tree ? dtree.get() : nullptr,
                              ws_v, pol, stream, sh, dgp);
        };
        if (test_graph) capture_and_run_once(stream, launch_f); else { launch_f(); ctx.sync(); }

        const auto h_ref = dout_r.download(), h_fus = dout_f.download();
        const double l2 = rel_l2(h_fus, to_f64_vec(h_ref));
        bool pass = std::isfinite(l2) && l2 < 0.01;
        double sl2 = 0.0;
        if (!with_conv && !with_tree) {
            const std::size_t nb = sz(m, sh.hidden / 32);
            std::vector<int32_t> x_qs_h(nb * 8u, 0);
            std::vector<float> x_ds_h(nb * 2u, 0.0f);
            for (std::size_t b = 0; b < nb; ++b) {
                float amax = 0.0f;
                for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[b * 32u + sz(j)]));
                const float d = amax * (1.0f / 127.0f), inv_d = amax > 0.0f ? 127.0f * (1.0f / amax) : 0.0f;
                int sum_q = 0;
                for (int j = 0; j < 32; ++j) {
                    const int q = std::clamp(static_cast<int>(std::nearbyint(x[b * 32u + sz(j)] * inv_d)), -127, 127);
                    sum_q += q;
                    reinterpret_cast<int8_t*>(x_qs_h.data())[b * 32u + sz(j)] = static_cast<int8_t>(q);
                }
                x_ds_h[b * 2u] = d;
                x_ds_h[b * 2u + 1u] = d * static_cast<float>(sum_q);
            }
            DeviceArray<int32_t> dx_qs(x_qs_h);
            DeviceArray<float> dx_ds(x_ds_h);
            const float* sp = moe::up_down_s8tc_slots(nullptr, m, didx.get(), dwts.get(), ex, ws_v,
                                                      pol, stream, sh, dgp, dx_qs.get(), dx_ds.get());
            ctx.sync();
            const auto h_slots = download_vec<float>(sp, sz(m, sh.top_k, sh.hidden));
            std::vector<float> sum_slots(sz(m, sh.hidden));
            for (int mi = 0; mi < m; ++mi) {
                for (int c = 0; c < sh.hidden; ++c) {
                    float acc = 0.0f;
                    for (int k = 0; k < sh.top_k; ++k) acc += h_slots[sz(mi * sh.top_k + k, sh.hidden) + sz(c)];
                    sum_slots[sz(mi, sh.hidden) + sz(c)] = round_bf16_f32(acc);
                }
            }
            sl2 = rel_l2(sum_slots, to_f64_vec(h_fus));
            pass &= (std::isfinite(sl2) && sl2 < 1e-5);
        }
        std::printf("%s s8tc fused H=%d I=%d m=%d conv=%d tree=%d dg=%d gr=%d: rel=%.5f sl=%.5f\n",
                    pass ? "PASS" : "FAIL", sh.hidden, sh.inter, m, int(with_conv), int(with_tree),
                    int(with_delta), int(test_graph), l2, sl2);
        ok &= pass;
    };

    using F = weights::ExpertFormat;
    using G = weights::GateUpLayout;
    constexpr moe::Shape k_q4 = nn::moe_shape(ModelConfig::qwen4_35b_a3b());
    const ExpertMatrix q4_w13_iq = make_expert_matrix(rng, 2 * k_q4.inter, k_q4.hidden, F::iq4_xs, 0.03),
                       q4_w2_iq = make_expert_matrix(rng, k_q4.hidden, k_q4.inter, F::iq4_xs, 0.03),
                       q4_w13_q4k = make_expert_matrix(rng, 2 * k_q4.inter, k_q4.hidden, F::q4_k, 0.03),
                       q4_w2_q4k = make_expert_matrix(rng, k_q4.hidden, k_q4.inter, F::q4_k, 0.03),
                       q4_w13_q2k = make_expert_matrix(rng, 2 * k_q4.inter, k_q4.hidden, F::q2_k, 0.03),
                       q4_w2_q2k = make_expert_matrix(rng, k_q4.hidden, k_q4.inter, F::q2_k, 0.03),
                       q4_w13_q3k = make_expert_matrix(rng, 2 * k_q4.inter, k_q4.hidden, F::q3_k, 0.03),
                       q4_w2_q3k = make_expert_matrix(rng, k_q4.hidden, k_q4.inter, F::q3_k, 0.03);
    const auto q4_w13_iq_p = repack_exact(q4_w13_iq), q4_w2_iq_p = repack_exact(q4_w2_iq),
               q4_w13_q4k_p = repack_exact(q4_w13_q4k), q4_w2_q4k_p = repack_exact(q4_w2_q4k),
               q4_w13_q2k_p = repack_exact(q4_w13_q2k), q4_w2_q2k_p = repack_exact(q4_w2_q2k),
               q4_w13_q3k_p = repack_exact(q4_w13_q3k), q4_w2_q3k_p = repack_exact(q4_w2_q3k);
    verify_dequant(q4_w13_iq, q4_w13_iq_p);
    verify_dequant(q4_w2_q4k, q4_w2_q4k_p);
    verify_dequant(q4_w13_q2k, q4_w13_q2k_p);
    verify_dequant(q4_w2_q2k, q4_w2_q2k_p);
    verify_dequant(q4_w13_q3k, q4_w13_q3k_p);
    verify_dequant(q4_w2_q3k, q4_w2_q3k_p);

    for (int m : {1, 2, 4, 8}) {
        compare_decode(k_q4, q4_w13_iq, q4_w13_iq_p, q4_w2_iq, &q4_w2_iq_p, G::split, m, false, false, false);
        compare_decode(k_q4, q4_w13_q4k, q4_w13_q4k_p, q4_w2_q4k, &q4_w2_q4k_p, G::split, m, false, false, false);
        compare_decode(k_q4, q4_w13_q2k, q4_w13_q2k_p, q4_w2_q2k, &q4_w2_q2k_p, G::split, m, false, false, false);
        compare_decode(k_q4, q4_w13_q3k, q4_w13_q3k_p, q4_w2_q3k, &q4_w2_q3k_p, G::split, m, false, false, false);
    }
    compare_decode(k_q4, q4_w13_iq, q4_w13_iq_p, q4_w2_q4k, &q4_w2_q4k_p, G::interleaved, 1, false, false, true);
    compare_decode(k_q4, q4_w13_q4k, q4_w13_q4k_p, q4_w2_iq, &q4_w2_iq_p, G::interleaved, 4, true, true, false);
    compare_decode(k_q4, q4_w13_q2k, q4_w13_q2k_p, q4_w2_q3k, &q4_w2_q3k_p, G::interleaved, 4, false, false, false);
    for (int t : {9, 32, 64, 200}) {
        compare_prefill(k_q4, q4_w13_iq, q4_w13_iq_p, q4_w2_iq, q4_w2_iq_p, G::split, t, false);
        compare_prefill(k_q4, q4_w13_q4k, q4_w13_q4k_p, q4_w2_q4k, q4_w2_q4k_p, G::interleaved, t, false);
        compare_prefill(k_q4, q4_w13_q2k, q4_w13_q2k_p, q4_w2_q2k, q4_w2_q2k_p, G::split, t, true);
        compare_prefill(k_q4, q4_w13_q3k, q4_w13_q3k_p, q4_w2_q3k, q4_w2_q3k_p, G::split, t, true);
    }
    {
        // Opposing 16-elem Q2_K min test: m0=15, m1=0, x[0..15]=+1, x[16..31]=-1 (sum32==0, exact!=-0).
        const moe::Shape msh{256, 256, 2, 1, false};
        std::vector<uint8_t> raw_w2(sz(2, msh.hidden) * 84u, 0u);
        for (int e = 0; e < 2; ++e) {
            for (int r = 0; r < msh.hidden; ++r) {
                uint8_t* blk = raw_w2.data() + sz(e * msh.hidden + r) * 84u;
                for (int s = 0; s < 16; ++s) blk[s] = (s & 1) ? 0x00u : 0xF0u;
                blk[80] = 0x00u; blk[81] = 0x3Cu;  // d = 1.0
                blk[82] = 0x00u; blk[83] = 0x3Cu;  // dmin = 1.0
            }
        }
        DeviceArray<uint8_t> d_w2(raw_w2);
        moe::repack_s8tc_inplace(d_w2.get(), 2, msh.hidden, msh.inter, F::q2_k, stream);
        std::vector<float> act_f(sz(2, msh.inter));
        for (int mi = 0; mi < 2; ++mi) {
            for (int c = 0; c < msh.inter; ++c) act_f[sz(mi, msh.inter) + sz(c)] = ((c & 31) < 16) ? 1.0f : -1.0f;
        }
        DeviceArray<uint16_t> d_act(to_bf16(act_f));
        DeviceArray<int32_t> d_idx(std::vector<int32_t>{0, 1});
        DeviceArray<float> d_wts(std::vector<float>{1.0f, 1.0f});
        weights::Expert ex{};
        ex.w2 = d_w2.get();
        ex.w2_format = F::q2_k;
        ex.w2_layout = weights::ExpertLayout::s8tc_16x256;
        for (int m_test : {1, 2}) {
            MoeWs ws(pol, m_test, 0, msh);
            ws.counters.zero(stream);
            auto ws_v = ws.view(true);
            DeviceArray<float> d_out(sz(m_test, msh.hidden));
            moe::down(d_act.get(), m_test, d_idx.get(), d_wts.get(), ex, nullptr, nullptr, d_out.get(),
                      nullptr, ws_v, pol, stream, msh);
            ctx.sync();
            const auto got = d_out.download();
            // 8 sub-blocks of 32: each has 16 elems * (-15) * (+1) + 16 elems * 0 * (-1) = -240 -> total -1920.
            double max_e = 0.0;
            for (float v : got) max_e = std::max(max_e, std::fabs(static_cast<double>(v) - (-1920.0)));
            const bool pass = max_e <= 16.0;
            std::printf("%s s8tc q2_k opposing-16-min m=%d: got[0]=%.1f want=-1920.0 max_err=%.2f\n",
                        pass ? "PASS" : "FAIL", m_test, got[0], max_e);
            ok &= pass;
        }
    }
    compare_prefill(k_q4, q4_w13_iq, q4_w13_iq_p, q4_w2_q4k, q4_w2_q4k_p, G::split, 19, true);
    compare_prefill(k_q4, q4_w13_q4k, q4_w13_q4k_p, q4_w2_iq, q4_w2_iq_p, G::interleaved, 19, true);

    verify_fused(k_q4, q4_w13_iq, q4_w13_iq_p, q4_w2_q4k, q4_w2_q4k_p, G::split, 8, false, false, false, true);
    verify_fused(k_q4, q4_w13_q4k, q4_w13_q4k_p, q4_w2_iq, q4_w2_iq_p, G::interleaved, 4, true, true, true, false);
    verify_fused(k_q4, q4_w13_iq, q4_w13_iq_p, q4_w2_iq, q4_w2_iq_p, G::split, 2, false, false, true, false);
    verify_fused(k_q4, q4_w13_q2k, q4_w13_q2k_p, q4_w2_q2k, q4_w2_q2k_p, G::split, 8, false, false, false, true);
    verify_fused(k_q4, q4_w13_q3k, q4_w13_q3k_p, q4_w2_q3k, q4_w2_q3k_p, G::split, 8, false, false, false, true);
    verify_fused(k_q4, q4_w13_q2k, q4_w13_q2k_p, q4_w2_q3k, q4_w2_q3k_p, G::interleaved, 4, true, true, true, false);

    for (int m : {16, 24, 32}) {
        const auto x = randn_bf16(rng, sz(m, k_q4.hidden), 1.0);
        const auto idx_h = make_routing(rng, m, k_q4.top_k, k_e_alloc);
        const auto wts_h = rand_uniform_vec(rng, sz(m, k_q4.top_k), 0.05, 0.25);
        DeviceArray<uint16_t> dx(to_bf16(x));
        DeviceArray<int32_t> didx(idx_h);
        DeviceArray<float> dwts(wts_h), dout(sz(m, k_q4.hidden));
        const weights::Expert ex = make_s8_ex(q4_w13_iq, &q4_w13_iq_p, q4_w2_q4k, &q4_w2_q4k_p, G::split);
        MoeWs ws(pol, m, 0, k_q4);
        ws.counters.zero(stream);
        auto ws_v = ws.view();
        auto launch_w = [&] {
            moe::up_down_s8tc(dx.get(), m, didx.get(), dwts.get(), ex, nullptr, nullptr, dout.get(),
                              nullptr, nullptr, ws_v, pol, stream, k_q4, nullptr);
        };
        if (m == 32) capture_and_run_once(stream, launch_w);
        else { launch_w(); ctx.sync(); }
        const auto h_out = dout.download();
        const auto ref_act = moe_up_ref(x, idx_h, q4_w13_iq, true, m, k_q4, true);
        const auto ref_out = moe_down_ref(ref_act, idx_h, wts_h, q4_w2_q4k, m, k_q4);
        const double l2 = rel_l2(h_out, ref_out);

        const float* sp = moe::up_down_s8tc_slots(dx.get(), m, didx.get(), dwts.get(), ex, ws_v,
                                                  pol, stream, k_q4, nullptr, nullptr, nullptr);
        ctx.sync();
        const auto h_slots = download_vec<float>(sp, sz(m, k_q4.top_k, k_q4.hidden));
        std::vector<float> sum_slots(sz(m, k_q4.hidden));
        for (int mi = 0; mi < m; ++mi) {
            for (int c = 0; c < k_q4.hidden; ++c) {
                float acc = 0.0f;
                for (int k = 0; k < k_q4.top_k; ++k) {
                    acc += h_slots[sz(mi * k_q4.top_k + k, k_q4.hidden) + sz(c)];
                }
                sum_slots[sz(mi, k_q4.hidden) + sz(c)] = round_bf16_f32(acc);
            }
        }
        const double sl2 = rel_l2(sum_slots, to_f64_vec(h_out));
        const bool pass = std::isfinite(l2) && l2 < 0.03 && std::isfinite(sl2) && sl2 < 1e-5;
        std::printf("%s s8tc 1D-persistent R=%d iq4_xs/q4_k: rel_l2=%.5f slots_l2=%.6f\n",
                    pass ? "PASS" : "FAIL", m, l2, sl2);
        ok &= pass;
    }

    {
        constexpr int k_m = 20;
        constexpr int k_active = 16;
        const auto x = randn_bf16(rng, sz(k_m, k_q4.hidden), 1.0);
        std::vector<int32_t> idx_h(sz(k_m, k_q4.top_k), -1);
        for (int mi = 0; mi < k_active; ++mi) {
            for (int k = 0; k < k_q4.top_k; ++k) {
                idx_h[sz(mi, k_q4.top_k) + sz(k)] = (mi * 3 + k) % k_e_alloc;
            }
        }
        const auto wts_h = rand_uniform_vec(rng, sz(k_m, k_q4.top_k), 0.05, 0.25);
        DeviceArray<uint16_t> dx(to_bf16(x));
        DeviceArray<int32_t> didx(idx_h);
        DeviceArray<float> dwts(wts_h), dout(sz(k_m, k_q4.hidden));
        const weights::Expert ex =
            make_s8_ex(q4_w13_iq, &q4_w13_iq_p, q4_w2_q4k, &q4_w2_q4k_p, G::split);
        MoeWs ws(pol, k_m, 0, k_q4);
        ws.counters.zero(stream);
        auto ws_v = ws.view();

        std::vector<float> h_first;
        bool det_ok = true;
        for (int rep = 0; rep < 5; ++rep) {
            dout.poison_nan(stream);
            if (rep == 4) {
                capture_and_run_once(stream, [&] {
                    moe::up_down_s8tc(dx.get(), k_m, didx.get(), dwts.get(), ex, nullptr, nullptr,
                                      dout.get(), nullptr, nullptr, ws_v, pol, stream, k_q4,
                                      nullptr);
                });
            } else {
                moe::up_down_s8tc(dx.get(), k_m, didx.get(), dwts.get(), ex, nullptr, nullptr,
                                  dout.get(), nullptr, nullptr, ws_v, pol, stream, k_q4, nullptr);
                ctx.sync();
            }
            const auto cur = dout.download();
            if (rep == 0) {
                h_first = cur;
            } else {
                det_ok &= (cur == h_first);
            }
        }

        std::vector<int32_t> idx_act(idx_h.begin(), idx_h.begin() + static_cast<std::ptrdiff_t>(sz(k_active, k_q4.top_k)));
        std::vector<float> x_act(x.begin(), x.begin() + static_cast<std::ptrdiff_t>(sz(k_active, k_q4.hidden)));
        std::vector<float> wts_act(wts_h.begin(), wts_h.begin() + static_cast<std::ptrdiff_t>(sz(k_active, k_q4.top_k)));
        const auto ref_act = moe_up_ref(x_act, idx_act, q4_w13_iq, true, k_active, k_q4, true);
        const auto ref_out = moe_down_ref(ref_act, idx_act, wts_act, q4_w2_q4k, k_active, k_q4);
        std::vector<float> got_act(h_first.begin(),
                                   h_first.begin() + static_cast<std::ptrdiff_t>(sz(k_active, k_q4.hidden)));
        const double l2_act = rel_l2(got_act, ref_out);
        bool pad_zero = true;
        for (std::size_t i = sz(k_active, k_q4.hidden); i < h_first.size(); ++i) {
            if (h_first[i] != 0.0f) pad_zero = false;
        }

        const float* sp = moe::up_down_s8tc_slots(dx.get(), k_m, didx.get(), dwts.get(), ex, ws_v,
                                                  pol, stream, k_q4, nullptr, nullptr, nullptr);
        ctx.sync();
        const auto h_slots = download_vec<float>(sp, sz(k_m, k_q4.top_k, k_q4.hidden));
        std::vector<float> sum_slots(sz(k_active, k_q4.hidden), 0.0f);
        for (int mi = 0; mi < k_active; ++mi) {
            for (int c = 0; c < k_q4.hidden; ++c) {
                float acc = 0.0f;
                for (int k = 0; k < k_q4.top_k; ++k) {
                    acc += h_slots[sz(mi * k_q4.top_k + k, k_q4.hidden) + sz(c)];
                }
                sum_slots[sz(mi, k_q4.hidden) + sz(c)] = round_bf16_f32(acc);
            }
        }
        const double sl2 = rel_l2(sum_slots, to_f64_vec(got_act));
        const bool pass = det_ok && pad_zero && std::isfinite(l2_act) && l2_act < 0.03 &&
                          std::isfinite(sl2) && sl2 < 1e-5;
        std::printf("%s s8tc colliding+padded R=20 det=%d pad0=%d rel_l2=%.5f slots_l2=%.6f\n",
                    pass ? "PASS" : "FAIL", int(det_ok), int(pad_zero), l2_act, sl2);
        ok &= pass;
    }

    {
        const moe::Shape ink_sh{k_h, k_i, k_e_total, k_topk, true};
        const ExpertMatrix w13 = make_expert_matrix(rng, 2 * k_i, k_h, F::q4_k, 0.03),
                           w2 = make_expert_matrix(rng, k_h, k_i, F::q8_0, 0.03);
        const auto w13_p = repack_exact(w13);
        verify_dequant(w13, w13_p);
        compare_decode(ink_sh, w13, w13_p, w2, nullptr, G::split, 1, true, false, false);
        compare_decode(ink_sh, w13, w13_p, w2, nullptr, G::split, 4, true, true, false);
    }
    {
        const moe::Shape fsh{k_h, 1024, k_e_total, k_topk, true};
        const ExpertMatrix w13 = make_expert_matrix(rng, 2 * fsh.inter, fsh.hidden, F::q4_k, 0.03),
                           w2 = make_expert_matrix(rng, fsh.hidden, fsh.inter, F::q4_k, 0.03);
        verify_fused(fsh, w13, repack_exact(w13), w2, repack_exact(w2), G::split, 8, true, true, false, true);
    }
    {
        const moe::Shape ash{1024, 512, 16, 2, false};
        const ExpertMatrix w13 = make_expert_matrix(rng, 2 * ash.inter, ash.hidden, F::iq4_xs, 0.03),
                           w2 = make_expert_matrix(rng, ash.hidden, ash.inter, F::q4_k, 0.03);
        const auto w13_p = repack_exact(w13), w2_p = repack_exact(w2);
        for (int m : {1, 4}) compare_decode(ash, w13, w13_p, w2, &w2_p, G::split, m, false, false, false);
    }
    DeviceArray<uint8_t> tiny(256);
    SEPPIA_TEST_THROWS(moe::repack_s8tc_inplace(tiny.get(), 1, 16, 256, F::q5_k, stream), std::runtime_error);
    SEPPIA_TEST_THROWS(moe::repack_s8tc_inplace(tiny.get(), 1, 16, 1152, F::q4_k, stream), std::runtime_error);
    SEPPIA_TEST_THROWS(moe::repack_s8tc_inplace(tiny.get() + 8, 1, 16, 256, F::iq4_xs, stream), std::runtime_error);
    return ok;
}

bool test_nvfp4_mma_atom_120a(const GpuContext& ctx) {
#ifndef SEPPIA_HAS_SM120A
    (void)ctx;
    std::printf("SKIP nvfp4_mma_atom_120a: built without sm_120a/sm_120f\n");
    return true;
#else
    if (!ctx.facts.has_block_scaled_mma) {
        std::printf("SKIP nvfp4_mma_atom_120a: GPU cc=%d lacks block_scaled_mma\n", ctx.facts.cc());
        return true;
    }
    auto e2m1_f32 = [](uint8_t nib) noexcept -> float {
        constexpr float k_mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
        return (nib & 8u) ? -k_mag[nib & 7u] : k_mag[nib & 7u];
    };
    constexpr uint8_t k_ue4m3[8] = {0x38u, 0x3Au, 0x3Cu, 0x3Eu, 0x40u, 0x42u, 0x44u, 0x46u};
    {
        DeviceArray<float> d_in(std::vector<float>{0.0f, 0.5f, 1.5f, -4.0f, 6.0f, -6.0f, 100.0f, -100.0f});
        DeviceArray<uint32_t> d_out(1);
        launch_nvfp4_cvt_probe_120a(d_in.get(), d_out.get(), ctx.stream.get());
        ctx.sync();
        const uint32_t got = d_out.download()[0];
        const bool pass = (got == 0xF7F7E310u);
        std::printf("%s nvfp4_cvt_120a: got=0x%08x want=0x%08x\n", pass ? "PASS" : "FAIL", got, 0xF7F7E310u);
        if (!pass) return false;
    }
    DeviceArray<uint8_t> d_ac(16 * 32), d_as(16 * 4), d_bc(8 * 32), d_bs(8 * 4);
    DeviceArray<float> d_c(16 * 8);
    std::vector<uint8_t> ac(16 * 32, 0), as(16 * 4, 0), bc(8 * 32, 0), bs(8 * 4, 0);
    float max_imp = 0.0f, max_den = 0.0f;
    for (int ta = 0; ta < 2; ++ta) {
        for (int tb = 0; tb < 4; ++tb) {
            for (int m = 0; m < 16; ++m) {
                for (int kb = 0; kb < 4; ++kb) {
                    std::fill(ac.begin(), ac.end(), 0u); std::fill(as.begin(), as.end(), 0u);
                    std::fill(bc.begin(), bc.end(), 0u); std::fill(bs.begin(), bs.end(), 0u);
                    const int ns = (m + kb + ta + tb) & 7;
                    const uint8_t aco = static_cast<uint8_t>(((m * 3 + kb + 1) % 7) + 1);
                    const uint8_t bco = static_cast<uint8_t>((((ns * 5 + kb + 1) % 7) + 1) | (((m ^ ns) & 1) ? 8u : 0u));
                    const uint8_t asc = k_ue4m3[(m + kb) & 7], bsc = k_ue4m3[(ns * 3 + kb) & 7];
                    const int kp = kb * 16 + ((m * 3 + ns) & 15);
                    ac[sz(m, 32) + sz(kp >> 1)] = (kp & 1) ? static_cast<uint8_t>(aco << 4) : aco;
                    bc[sz(ns, 32) + sz(kp >> 1)] = (kp & 1) ? static_cast<uint8_t>(bco << 4) : bco;
                    as[sz(m, 4) + sz(kb)] = asc;
                    bs[sz(ns, 4) + sz(kb)] = bsc;
                    d_ac.upload(ac); d_as.upload(as); d_bc.upload(bc); d_bs.upload(bs);
                    launch_nvfp4_mma_probe_120a(ta, tb, d_ac.get(), d_as.get(), d_bc.get(), d_bs.get(), d_c.get(), ctx.stream.get());
                    ctx.sync();
                    const auto got = d_c.download();
                    const float exp = e2m1_f32(aco) * fp8_e4m3_to_f32(asc) * e2m1_f32(bco) * fp8_e4m3_to_f32(bsc);
                    for (int rm = 0; rm < 16; ++rm) for (int rn = 0; rn < 8; ++rn)
                        max_imp = std::max(max_imp, std::fabs(got[sz(rm, 8) + sz(rn)] - ((rm == m && rn == ns) ? exp : 0.0f)));
                }
            }
        }
    }
    Rng rng(1204);
    for (int ta = 0; ta < 2; ++ta) {
        for (int tb = 0; tb < 4; ++tb) {
            for (uint8_t& c : ac) c = static_cast<uint8_t>(rng.next());
            for (uint8_t& c : bc) c = static_cast<uint8_t>(rng.next());
            for (uint8_t& s : as) s = k_ue4m3[rng.next() & 7];
            for (uint8_t& s : bs) s = k_ue4m3[rng.next() & 7];
            d_ac.upload(ac); d_as.upload(as); d_bc.upload(bc); d_bs.upload(bs);
            launch_nvfp4_mma_probe_120a(ta, tb, d_ac.get(), d_as.get(), d_bc.get(), d_bs.get(), d_c.get(), ctx.stream.get());
            ctx.sync();
            const auto got = d_c.download();
            for (int m = 0; m < 16; ++m) {
                for (int n = 0; n < 8; ++n) {
                    float ref = 0.0f;
                    for (int kb = 0; kb < 4; ++kb) {
                        float bd = 0.0f;
                        for (int j = 0; j < 16; ++j) {
                            const int k = kb * 16 + j;
                            const uint8_t ab = ac[sz(m, 32) + sz(k >> 1)], bb = bc[sz(n, 32) + sz(k >> 1)];
                            bd += e2m1_f32((k & 1) ? (ab >> 4) : (ab & 0xFu)) * e2m1_f32((k & 1) ? (bb >> 4) : (bb & 0xFu));
                        }
                        ref += bd * fp8_e4m3_to_f32(as[sz(m, 4) + sz(kb)]) * fp8_e4m3_to_f32(bs[sz(n, 4) + sz(kb)]);
                    }
                    max_den = std::max(max_den, std::fabs(got[sz(m, 8) + sz(n)] - ref));
                }
            }
        }
    }
    const bool pass = (max_imp == 0.0f && max_den == 0.0f);
    std::printf("%s nvfp4_mma_atom_120a: impulse_err=%.1f dense_err=%.1f (exact 0.0f)\n",
                pass ? "PASS" : "FAIL", max_imp, max_den);
    return pass;
#endif
}

bool test_quantize_nvfp4_120a(const GpuContext& ctx, Rng& rng) {
    const auto pol = nn::moe_policy(ctx.facts, ctx.paths);
    if (!moe::wgemm_nvfp4_supported(weights::ExpertFormat::nvfp4, weights::GateUpLayout::interleaved,
                                    true, pol, nn::moe_shape(ModelConfig::qwen4_35b_a3b()))) {
        return true;
    }
    moe::quantize_nvfp4(nullptr, 0, 16, nullptr, nullptr, nullptr, ctx.stream.get());
    DeviceArray<uint16_t> tx(32);
    DeviceArray<uint8_t> tc(32), ts(16);
    DeviceArray<float> tf(4);
    SEPPIA_TEST_THROWS(moe::quantize_nvfp4(tx.get(), 1, 24, tc.get(), ts.get(), tf.get(), ctx.stream.get()), std::runtime_error);
    SEPPIA_TEST_THROWS(moe::quantize_nvfp4(tx.get() + 1, 1, 16, tc.get(), ts.get(), tf.get(), ctx.stream.get()), std::runtime_error);
    SEPPIA_TEST_THROWS(moe::quantize_nvfp4(tx.get(), 1, 16, tc.get() + 4, ts.get(), tf.get(), ctx.stream.get()), std::runtime_error);

    bool ok = true;
    for (int cols : {16, 512, 1152, 1536, 2048, 2304, 4096, 8192, 9216}) {
        constexpr int rows = 12;
        std::vector<float> x = randn_bf16(rng, sz(rows, cols), 1.0);
        x[sz(1, cols) + 7] = 1024.0f;
        std::fill_n(&x[sz(2, cols)], cols, 0.0f);
        std::fill_n(&x[sz(3, cols)], cols, 1e-37f);
        x[sz(4, cols) + 0] = std::numeric_limits<float>::quiet_NaN();
        x[sz(4, cols) + 1] = std::numeric_limits<float>::infinity();
        x[sz(4, cols) + 2] = -std::numeric_limits<float>::infinity();
        for (int c = 0; c < cols; ++c) {
            x[sz(5, cols) + sz(c)] = (c & 1) ? std::numeric_limits<float>::quiet_NaN()
                                             : std::numeric_limits<float>::infinity();
        }
        if (cols >= 32) {
            std::fill_n(&x[sz(7, cols)], cols, 0.0f);
            x[sz(7, cols) + 0] = 1.1754944e-38f;
            x[sz(7, cols) + 16] = 1e-34f;
        }
        std::vector<uint16_t> x_bf(x.size());
        for (std::size_t i = 0; i < x.size(); ++i) {
            x_bf[i] = std::isnan(x[i]) ? 0x7FC0u : (std::isinf(x[i]) ? (x[i] > 0 ? 0x7F80u : 0xFF80u) : f32_to_bf16(x[i]));
        }
        DeviceArray<uint16_t> d_x(x_bf);
        DeviceArray<uint8_t> d_c(sz(rows, cols / 2)), d_s(sz(rows, cols / 16));
        DeviceArray<float> d_f(rows);
        moe::quantize_nvfp4(d_x.get(), rows, cols, d_c.get(), d_s.get(), d_f.get(), ctx.stream.get());
        ctx.sync();
        const auto codes = d_c.download(), scales = d_s.download();
        const auto factors = d_f.download();
        int bad_s = 0, bad_f = 0;
        for (uint8_t s : scales) bad_s += (s == 0x7Fu || (s & 0x80u) != 0u);
        for (float f : factors) bad_f += (!std::isfinite(f) || f < 0.0f);
        bool sp_ok = (factors[2] == 0.0f && factors[3] == 0.0f && factors[5] == 0.0f && factors[4] > 0.0f && std::isfinite(factors[4]));
        if (cols >= 32) {
            sp_ok &= (factors[7] > 0.0f && std::isfinite(factors[7]));
            for (int b = 0; b < 8; ++b) sp_ok &= (codes[sz(7, cols / 2) + sz(b)] == 0u);
        }
        std::vector<float> deq(sz(cols));
        double max_rel = 0.0;
        for (int r : {0, 1, 6, 11}) {
            model::dequant_nvfp4_native_row_f32(&codes[sz(r, cols / 2)], &scales[sz(r, cols / 16)], cols, deq.data(), factors[sz(r)]);
            std::vector<double> ref(sz(cols));
            for (int c = 0; c < cols; ++c) ref[sz(c)] = x[sz(r, cols) + sz(c)];
            max_rel = std::max(max_rel, rel_l2(deq, ref));
        }
        const bool pass = (bad_s == 0 && bad_f == 0 && sp_ok && max_rel < 0.14);
        std::printf("%s quantize_nvfp4 cols=%d: bad_sc=%d bad_f=%d special=%d rel_l2=%.4f\n",
                    pass ? "PASS" : "FAIL", cols, bad_s, bad_f, int(sp_ok), max_rel);
        ok &= pass;
    }
    return ok;
}

bool test_prefill_moe_nvfp4_120a(const GpuContext& ctx, Rng& rng) {
    const auto pol = nn::moe_policy(ctx.facts, ctx.paths);
    constexpr moe::Shape k_q4 = nn::moe_shape(ModelConfig::qwen4_35b_a3b()), k_i2{},
                         k_gen{1536, 512, 64, 4, false};
    if (!moe::wgemm_nvfp4_supported(weights::ExpertFormat::nvfp4, weights::GateUpLayout::interleaved, true, pol, k_q4)) {
        SEPPIA_TEST_CHECK(!moe::wgemm_nvfp4_supported(weights::ExpertFormat::nvfp4, weights::GateUpLayout::interleaved, false, pol, k_q4));
        std::printf("PASS wgemm_nvfp4_120a fallback check (cc=%d, block_scaled_mma=%d)\n",
                    ctx.facts.cc(), int(pol.block_scaled_mma));
        return true;
    }
    moe::wgemm_gate_up_nvfp4({}, nullptr, nullptr, nullptr, 0, {}, nullptr, pol, ctx.stream.get());
    moe::wgemm_down_nvfp4({}, nullptr, nullptr, nullptr, 0, {}, nullptr, pol, ctx.stream.get());

    bool ok = true;
    auto run_shape = [&](const char* label, const moe::Shape& sh, std::initializer_list<int> tok_list) {
        const ExpertMatrix w13 = make_expert_matrix(rng, 2 * sh.inter, sh.hidden, weights::ExpertFormat::nvfp4, 0.03),
                           w2 = make_expert_matrix(rng, sh.hidden, sh.inter, weights::ExpertFormat::nvfp4, 0.03);
        const weights::Expert ex = make_expert_desc(w13, w2, weights::GateUpLayout::interleaved);
        const auto w13_c = w13.codes->download(), w13_s = w13.scales->download();
        const auto w13_f = w13.factor->download();
        const auto w2_c = w2.codes->download(), w2_s = w2.scales->download();
        const auto w2_f = w2.factor->download();
        for (int tokens : tok_list) {
            PrefillSetup pf(ctx, rng, pol, sh, tokens, !sh.softcap_act);
            DeviceArray<uint8_t> d_xc(sz(tokens, sh.hidden / 2)), d_xs(sz(tokens, sh.hidden / 16)),
                d_ac(sz(tokens, sh.top_k, sh.inter / 2)), d_as(sz(tokens, sh.top_k, sh.inter / 16));
            DeviceArray<float> d_xf(sz(tokens)), d_af(sz(tokens, sh.top_k));
            moe::quantize_nvfp4(pf.d_x.get(), tokens, sh.hidden, d_xc.get(), d_xs.get(), d_xf.get(), ctx.stream.get());
            moe::wgemm_gate_up_nvfp4(ex, d_xc.get(), d_xs.get(), d_xf.get(), tokens, pf.work, pf.d_act.get(), pol, ctx.stream.get());
            moe::quantize_nvfp4(pf.d_act.get(), tokens * sh.top_k, sh.inter, d_ac.get(), d_as.get(), d_af.get(), ctx.stream.get());
            moe::wgemm_down_nvfp4(ex, d_ac.get(), d_as.get(), d_af.get(), tokens, pf.work, pf.d_down.get(), pol, ctx.stream.get());
            ctx.sync();
            const auto idx = pf.d_idx.download(), pos = pf.pos_of();
            const auto xc = d_xc.download(), xs = d_xs.download(), ac = d_ac.download(), as = d_as.download();
            const auto xf = d_xf.download(), af = d_af.download();
            const auto act_g = bf16_download(pf.d_act), down_g = bf16_download(pf.d_down);
            std::vector<float> got_a, got_d, xq_r(sz(sh.hidden)), aq_r(sz(sh.inter)), gr(sz(sh.hidden)), ur(sz(sh.hidden)), dr(sz(sh.inter));
            std::vector<double> ref_a, ref_d;
            for (int t = 0; t < tokens; t += std::max(1, tokens / 8)) {
                model::dequant_nvfp4_native_row_f32(&xc[sz(t, sh.hidden / 2)], &xs[sz(t, sh.hidden / 16)], sh.hidden, xq_r.data(), xf[sz(t)]);
                for (int k = 0; k < sh.top_k; ++k) {
                    const int dst = t * sh.top_k + k, e = idx[sz(dst)], pp = pos[sz(dst)];
                    for (int i = 0; i < sh.inter; i += std::max(1, sh.inter / 16)) {
                        const std::size_t g_idx = sz(e * 2 * sh.inter + 2 * i);
                        model::dequant_nvfp4_native_row_f32(&w13_c[g_idx * sz(sh.hidden / 2)], &w13_s[g_idx * sz(sh.hidden / 16)], sh.hidden, gr.data(), w13_f[sz(e)]);
                        model::dequant_nvfp4_native_row_f32(&w13_c[(g_idx + 1) * sz(sh.hidden / 2)], &w13_s[(g_idx + 1) * sz(sh.hidden / 16)], sh.hidden, ur.data(), w13_f[sz(e)]);
                        double g = 0, u = 0;
                        for (int c = 0; c < sh.hidden; ++c) { g += static_cast<double>(gr[sz(c)]) * xq_r[sz(c)]; u += static_cast<double>(ur[sz(c)]) * xq_r[sz(c)]; }
                        ref_a.push_back(sh.softcap_act ? swiglu_ref(g, u) : (silu_f64(g) * u));
                        got_a.push_back(act_g[sz(pp, sh.inter) + sz(i)]);
                    }
                    model::dequant_nvfp4_native_row_f32(&ac[sz(pp, sh.inter / 2)], &as[sz(pp, sh.inter / 16)], sh.inter, aq_r.data(), af[sz(pp)]);
                    for (int n = 0; n < sh.hidden; n += std::max(1, sh.hidden / 16)) {
                        const std::size_t d_idx = sz(e, sh.hidden) + sz(n);
                        model::dequant_nvfp4_native_row_f32(&w2_c[d_idx * sz(sh.inter / 2)], &w2_s[d_idx * sz(sh.inter / 16)], sh.inter, dr.data(), w2_f[sz(e)]);
                        double acc = 0;
                        for (int c = 0; c < sh.inter; ++c) acc += static_cast<double>(dr[sz(c)]) * aq_r[sz(c)];
                        ref_d.push_back(acc);
                        got_d.push_back(down_g[sz(dst, sh.hidden) + sz(n)]);
                    }
                }
            }
            char what[96];
            std::snprintf(what, sizeof(what), "wgemm_gate_up_nvfp4 %s T=%d", label, tokens);
            ok &= OracleCheck{what, 1.0 / 64.0, 2e-3 + 2e-3 * rms(ref_a), 1.0}(got_a, ref_a);
            std::snprintf(what, sizeof(what), "wgemm_down_nvfp4 %s T=%d", label, tokens);
            ok &= OracleCheck{what, 1.0 / 64.0, 1e-3 + 2e-3 * rms(ref_d), 1.0}(got_d, ref_d);
        }
    };
    run_shape("qwen4", k_q4, {9, 16, 17, 31, 32, 33, 48, 64, 127, 128, 129, 256, 512, 513, 1024, 4096});
    run_shape("inkling2", k_i2, {17, 64, 513, 1024});
    run_shape("generic", k_gen, {33, 129, 513});

    {
        const ExpertMatrix w13 = make_expert_matrix(rng, 2 * k_q4.inter, k_q4.hidden, weights::ExpertFormat::nvfp4, 0.03),
                           w2 = make_expert_matrix(rng, k_q4.hidden, k_q4.inter, weights::ExpertFormat::nvfp4, 0.03);
        gpu::Paths fp8_paths = ctx.paths;
        fp8_paths.moe_mma = gpu::MoeMmaPath::bf16_dequant;
        nn::MoE moe_nv{};
        moe_nv.experts = make_expert_desc(w13, w2, weights::GateUpLayout::interleaved);
        moe_nv.facts = &ctx.facts; moe_nv.paths = &ctx.paths; moe_nv.shape = k_q4;
        nn::MoE moe_fp8 = moe_nv;
        moe_fp8.paths = &fp8_paths;

        auto measure_prefill = [&](const nn::MoE& layer, int tok) {
            const float dummy = 0.0f;
            nn::Ctx m = nn::Ctx::measure();
            layer.prefill(m, nn::Tensor<const __nv_bfloat16>{nullptr, tok, k_q4.hidden}, &dummy,
                          nn::Tensor<__nv_bfloat16>{nullptr, tok, k_q4.hidden}, {}, nullptr,
                          RouterScore::softmax);
            return m.total_bytes();
        };
        const std::size_t b_nv = measure_prefill(moe_nv, 600), b_fp8 = measure_prefill(moe_fp8, 600);
        ok &= (b_nv < b_fp8);
        std::printf("%s nn::MoE::prefill nvfp4 scratch: nvfp4=%zu B < fp8=%zu B\n", b_nv < b_fp8 ? "PASS" : "FAIL", b_nv, b_fp8);

        moe::ExpertLora dummy_lora{};
        dummy_lora.n_w1 = 1; dummy_lora.w1[0].rank = 16;
        nn::MoE m_nvl = moe_nv, m_f8l = moe_fp8;
        m_nvl.lora = &dummy_lora; m_f8l.lora = &dummy_lora;
        const std::size_t b_nvl = measure_prefill(m_nvl, 600), b_f8l = measure_prefill(m_f8l, 600);
        ok &= (b_nvl == b_f8l);
        std::printf("%s nn::MoE::prefill lora measure: %zu B == %zu B\n", b_nvl == b_f8l ? "PASS" : "FAIL", b_nvl, b_f8l);

        DeviceArray<uint8_t> scr_nv(b_nv), scr_ref(b_fp8);
        for (int tokens : {8, 48, 64}) {
            PrefillSetup pf(ctx, rng, pol, k_q4, tokens, true);
            DeviceArray<uint16_t> d_out_nv(sz(tokens, k_q4.hidden)), d_out_ref(sz(tokens, k_q4.hidden));
            auto run_layer = [&](const nn::MoE& layer, DeviceArray<uint8_t>& scr, DeviceArray<uint16_t>& out) {
                nn::Ctx c = nn::Ctx::over(scr.get(), scr.bytes(), ctx.stream.get());
                layer.prefill(c, {reinterpret_cast<const __nv_bfloat16*>(pf.d_x.get()), tokens, k_q4.hidden},
                              pf.d_logits.get(), {reinterpret_cast<__nv_bfloat16*>(out.get()), tokens, k_q4.hidden},
                              {}, nullptr, RouterScore::softmax);
            };
            run_layer(moe_nv, scr_nv, d_out_nv);
            run_layer(moe_fp8, scr_ref, d_out_ref);
            if (tokens <= 8) {
                moe::wgemm_gate_up(moe_nv.experts, pf.d_x.get(), tokens, pf.work, pf.d_act.get(), pol, ctx.stream.get());
                moe::wgemm_down(moe_nv.experts, pf.d_act.get(), tokens, pf.work, pf.d_down.get(), pol, ctx.stream.get());
                moe::combine(pf.d_down.get(), pf.d_wts.get(), tokens, pf.d_out.get(), ctx.stream.get(), k_q4);
                ctx.sync();
                const double l2 = rel_l2(bf16_download(d_out_nv), to_f64_vec(bf16_download(pf.d_out)));
                ok &= (std::isfinite(l2) && l2 == 0.0);
                std::printf("%s nn::MoE::prefill end-to-end T=%d (W4A16 exact): rel_l2=%.6f\n", l2 == 0.0 ? "PASS" : "FAIL", tokens, l2);
            } else {
                ctx.sync();
                char tag[96];
                std::snprintf(tag, sizeof(tag), "nn::MoE::prefill end-to-end T=%d (W4A4 vs W4A8)",
                              tokens);
                ok &= check_rel_l2(tag, bf16_download(d_out_nv), to_f64_vec(bf16_download(d_out_ref)),
                                   0.22);
            }
        }
    }
    return ok;
}

}  // namespace

bool test_moe_nvfp4_fp16tc_outlier_and_spills(const GpuContext& ctx, Rng& rng) {
    bool ok = true;
    const moe::Shape shapes[] = {
        nn::moe_shape(ModelConfig::qwen4_35b_a3b()),
        moe::Shape{},
    };
    const char* labels[] = {"qwen4", "inkling2"};
    const moe::LaunchPolicy pol = nn::moe_policy(ctx.facts, ctx.paths);

    for (int si = 0; si < 2; ++si) {
        const moe::Shape& sh = shapes[si];
        const ExpertMatrix w13 =
            make_expert_matrix(rng, 2 * sh.inter, sh.hidden, weights::ExpertFormat::nvfp4, 0.03);
        const ExpertMatrix w2 =
            make_expert_matrix(rng, sh.hidden, sh.inter, weights::ExpertFormat::nvfp4, 0.03);

        for (weights::GateUpLayout layout :
             {weights::GateUpLayout::interleaved, weights::GateUpLayout::split}) {
            if (si == 1 && layout == weights::GateUpLayout::split) continue;
            const bool split = (layout == weights::GateUpLayout::split);
            const weights::Expert ex = make_expert_desc(w13, w2, layout);

            for (int r : {1, 8, 16, 24, 32}) {
                SEPPIA_TEST_CHECK(moe::supports_nvfp4_bf16tc_decode(ex, r, sh));
                const std::vector<int32_t> idx = make_routing(rng, r, sh.top_k, k_e_alloc);
                const std::vector<float> wts = rand_uniform_vec(rng, sz(r, sh.top_k), 0.2, 1.5);
                std::vector<float> x = randn_bf16(rng, sz(r, sh.hidden), 0.5);
                std::vector<float> act_ext = randn_bf16(rng, sz(r, sh.top_k, sh.inter), 0.5);

                for (int mi = 0; mi < r; ++mi) {
                    const std::size_t xb = sz(mi, sh.hidden);
                    x[xb + sz((mi * 17) % sh.hidden)] =
                        round_bf16_f32((mi & 1) ? -100000.0f : 120000.0f);
                    for (int k = 0; k < sh.top_k; ++k) {
                        const std::size_t ab = sz(mi * sh.top_k + k, sh.inter);
                        act_ext[ab + 0] = round_bf16_f32(((mi + k) & 1) ? -100000.0f : 150000.0f);
                        act_ext[ab + 131] = round_bf16_f32(250000.0f);
                        act_ext[ab + 257] = round_bf16_f32(1e-6f);
                    }
                }

                DeviceArray<uint16_t> dx(to_bf16(x));
                DeviceArray<uint16_t> dact_up(sz(r, sh.top_k, sh.inter));
                DeviceArray<uint16_t> dact_ext(to_bf16(act_ext));
                DeviceArray<int32_t> didx(idx);
                DeviceArray<float> dwts(wts);
                DeviceArray<float> dout_down(sz(r, sh.hidden));
                DeviceArray<float> dslots(sz(r, sh.top_k, sh.hidden));

                const std::size_t ws_bytes = moe::nvfp4_bf16tc_scratch_bytes(r, sh);
                DeviceArray<uint8_t> dws(ws_bytes);
                moe::Workspace ws{dws.get(), dws.bytes(), nullptr, 0};

                dact_up.poison_nan(ctx.stream.get());
                dout_down.poison_nan(ctx.stream.get());
                dslots.poison_nan(ctx.stream.get());
                dws.poison(0xA5, ctx.stream.get());

                moe::up(dx.get(), r, didx.get(), ex, dact_up.get(), pol, ctx.stream.get(), sh,
                        nullptr, &ws);
                moe::down(dact_ext.get(), r, didx.get(), dwts.get(), ex, nullptr, nullptr,
                          dout_down.get(), nullptr, ws, pol, ctx.stream.get(), sh);
                moe::down_nvfp4_bf16tc_slots(dact_ext.get(), r, didx.get(), dwts.get(), ex,
                                             dslots.get(), ws, pol, ctx.stream.get(), sh);
                ctx.sync();

                const auto got_up = bf16_download(dact_up);
                const auto got_down = dout_down.download();
                const auto got_slots = dslots.download();

                for (float v : got_up) {
                    if (!std::isfinite(v)) ok = false;
                }
                for (float v : got_down) {
                    if (!std::isfinite(v)) ok = false;
                }
                for (float v : got_slots) {
                    if (!std::isfinite(v)) ok = false;
                }

                const auto ref_up = moe_up_ref(x, idx, w13, split, r, sh, false, true);
                const auto ref_down = moe_down_ref(act_ext, idx, wts, w2, r, sh, true);
                const double up_err = rel_l2(got_up, ref_up);
                const double dn_err = rel_l2(got_down, ref_down);

                std::vector<float> reduced_from_slots(sz(r, sh.hidden), 0.0f);
                for (int mi = 0; mi < r; ++mi) {
                    for (int c = 0; c < sh.hidden; ++c) {
                        float acc = 0.0f;
                        for (int k = 0; k < sh.top_k; ++k) {
                            acc += got_slots[sz(mi * sh.top_k + k, sh.hidden) + sz(c)];
                        }
                        reduced_from_slots[sz(mi, sh.hidden) + sz(c)] = round_bf16_f32(acc);
                    }
                }
                const double slots_err = rel_l2(reduced_from_slots, ref_down);

                const float* fused_slots_dev =
                    moe::up_down_nvfp4_slots(dx.get(), r, didx.get(), dwts.get(), ex, ws, pol,
                                             ctx.stream.get(), sh);
                ctx.sync();
                const auto got_fused_slots =
                    download_vec<float>(fused_slots_dev, sz(r, sh.top_k, sh.hidden));
                for (float v : got_fused_slots) {
                    if (!std::isfinite(v)) ok = false;
                }
                std::vector<float> got_fused_sum(sz(r, sh.hidden), 0.0f);
                for (int mi = 0; mi < r; ++mi) {
                    for (int c = 0; c < sh.hidden; ++c) {
                        float acc = 0.0f;
                        for (int k = 0; k < sh.top_k; ++k) {
                            acc += got_fused_slots[sz(mi * sh.top_k + k, sh.hidden) + sz(c)];
                        }
                        got_fused_sum[sz(mi, sh.hidden) + sz(c)] = round_bf16_f32(acc);
                    }
                }
                const auto ref_fused_down = moe_down_ref(got_up, idx, wts, w2, r, sh, true);
                const double fused_err = rel_l2(got_fused_sum, ref_fused_down);

                const bool step_ok =
                    (up_err <= 0.005 && dn_err <= 0.005 && slots_err <= 0.005 &&
                     fused_err <= 0.005);
                ok &= step_ok;
                std::printf(
                    "%s nvfp4_fp16tc_outlier %s/%s R=%d: up=%.5f down=%.5f slots=%.5f fused=%.5f\n",
                    step_ok ? "PASS" : "FAIL", labels[si], split ? "split" : "interleaved", r,
                    up_err, dn_err, slots_err, fused_err);

                if (r == 32) {
                    const auto x_norm = randn_bf16(rng, sz(r, sh.hidden), 0.5);
                    const auto act_norm = randn_bf16(rng, sz(r, sh.top_k, sh.inter), 0.5);
                    DeviceArray<uint16_t> dxn(to_bf16(x_norm));
                    DeviceArray<uint16_t> dan(to_bf16(act_norm));
                    dact_up.poison_nan(ctx.stream.get());
                    dout_down.poison_nan(ctx.stream.get());
                    moe::up(dxn.get(), r, didx.get(), ex, dact_up.get(), pol, ctx.stream.get(), sh,
                            nullptr, &ws);
                    moe::down(dan.get(), r, didx.get(), dwts.get(), ex, nullptr, nullptr,
                              dout_down.get(), nullptr, ws, pol, ctx.stream.get(), sh);
                    ctx.sync();
                    const auto gun = bf16_download(dact_up);
                    const auto gdn = dout_down.download();
                    const auto run = moe_up_ref(x_norm, idx, w13, split, r, sh, false, true);
                    const auto rdn = moe_down_ref(act_norm, idx, wts, w2, r, sh, true, &gdn);
                    char tag_u[96];
                    char tag_d[96];
                    std::snprintf(tag_u, sizeof(tag_u), "nvfp4_fp16tc_norm %s/%s up R=32",
                                  labels[si], split ? "split" : "interleaved");
                    std::snprintf(tag_d, sizeof(tag_d), "nvfp4_fp16tc_norm %s/%s down R=32",
                                  labels[si], split ? "split" : "interleaved");
                    ok &= OracleCheck{tag_u, 1.0 / 64.0, 2e-3 + 2e-3 * rms(run), 0.02}(gun, run);
                    ok &= OracleCheck{tag_d, 1.0 / 64.0, 1e-4 + 2e-3 * rms(rdn), 0.02}(gdn, rdn);
                }

                if (si == 0 && !split && r == 32) {
                    DeviceArray<float> dslots_g(sz(r, sh.top_k, sh.hidden));
                    dslots_g.poison_nan(ctx.stream.get());
                    capture_and_run_once(ctx.stream.get(), [&] {
                        const float* p = moe::up_down_nvfp4_slots(dx.get(), r, didx.get(),
                                                                  dwts.get(), ex, ws, pol,
                                                                  ctx.stream.get(), sh);
                        CUDA_CHECK(cudaMemcpyAsync(dslots_g.get(), p, dslots_g.bytes(),
                                                   cudaMemcpyDeviceToDevice, ctx.stream.get()));
                    });
                    const bool graph_ok = (dslots_g.download() == got_fused_slots);
                    ok &= graph_ok;
                    std::printf("%s nvfp4_fp16tc graph bit-identity R=32\n",
                                graph_ok ? "PASS" : "FAIL");
                }
            }
        }
    }
    return ok;
}

bool test_nvfp4_and_s8tc_multilayer_pdl_graph_parity(const GpuContext& ctx, Rng& rng) {
    constexpr int k_layers = 40;
    constexpr int k_patterns = 8;
    const Stream stream = ctx.stream.get();
    const moe::Shape sh = nn::moe_shape(ModelConfig::qwen4_35b_a3b());

    moe::LaunchPolicy pol = nn::moe_policy(ctx.facts, ctx.paths);
    pol.pdl = ctx.facts.has_pdl;

    const ExpertMatrix nv_w13 =
        make_expert_matrix(rng, 2 * sh.inter, sh.hidden, weights::ExpertFormat::nvfp4, 0.03);
    const ExpertMatrix nv_w2 =
        make_expert_matrix(rng, sh.hidden, sh.inter, weights::ExpertFormat::nvfp4, 0.03);
    const weights::Expert ex_nv = make_expert_desc(nv_w13, nv_w2, weights::GateUpLayout::split);

    const ExpertMatrix s8_w13 =
        make_expert_matrix(rng, 2 * sh.inter, sh.hidden, weights::ExpertFormat::iq4_xs, 0.03);
    const ExpertMatrix s8_w2 =
        make_expert_matrix(rng, sh.hidden, sh.inter, weights::ExpertFormat::iq4_xs, 0.03);
    DeviceArray<uint8_t> s8_w13_p(s8_w13.codes->download());
    DeviceArray<uint8_t> s8_w2_p(s8_w2.codes->download());
    moe::repack_s8tc_inplace(s8_w13_p.get(), k_e_alloc, s8_w13.rows, s8_w13.cols, s8_w13.fmt,
                             stream);
    moe::repack_s8tc_inplace(s8_w2_p.get(), k_e_alloc, s8_w2.rows, s8_w2.cols, s8_w2.fmt, stream);
    ctx.sync();
    weights::Expert ex_s8 = make_expert_desc(s8_w13, s8_w2, weights::GateUpLayout::split);
    ex_s8.w13 = s8_w13_p.get();
    ex_s8.w13_layout = weights::ExpertLayout::s8tc_16x256;
    ex_s8.w2 = s8_w2_p.get();
    ex_s8.w2_layout = weights::ExpertLayout::s8tc_16x256;

    bool ok = true;
    for (int r : {1, 8, 20, 32}) {
        std::vector<std::vector<float>> xs(k_patterns);
        std::vector<std::vector<int32_t>> idxs(k_patterns);
        std::vector<std::vector<float>> wtss(k_patterns);
        std::vector<DeviceArray<uint16_t>> dxs;
        std::vector<DeviceArray<int32_t>> didxs;
        std::vector<DeviceArray<float>> dwtss;
        std::vector<std::vector<double>> ref_nv(k_patterns);
        std::vector<std::vector<double>> ref_s8(k_patterns);
        dxs.reserve(k_patterns);
        didxs.reserve(k_patterns);
        dwtss.reserve(k_patterns);

        auto quant_dequant_q8_1 = [](const std::vector<float>& src, int cols) {
            std::vector<float> dst(src.size(), 0.0f);
            const std::size_t n_blks = src.size() / 32u;
            (void)cols;
            for (std::size_t b = 0; b < n_blks; ++b) {
                float amax = 0.0f;
                for (int j = 0; j < 32; ++j) {
                    amax = std::max(amax, std::fabs(src[b * 32u + static_cast<std::size_t>(j)]));
                }
                const float d = amax * (1.0f / 127.0f);
                const float inv_d = amax > 0.0f ? (127.0f * (1.0f / amax)) : 0.0f;
                for (int j = 0; j < 32; ++j) {
                    const int q = std::clamp(
                        static_cast<int>(std::nearbyint(
                            src[b * 32u + static_cast<std::size_t>(j)] * inv_d)),
                        -127, 127);
                    dst[b * 32u + static_cast<std::size_t>(j)] = static_cast<float>(q) * d;
                }
            }
            return dst;
        };

        for (int p = 0; p < k_patterns; ++p) {
            xs[p] = randn_bf16(rng, sz(r, sh.hidden), 0.5);
            idxs[p] = make_routing(rng, r, sh.top_k, k_e_alloc);
            wtss[p] = rand_uniform_vec(rng, sz(r, sh.top_k), 0.2, 1.2);
            dxs.emplace_back(to_bf16(xs[p]));
            didxs.emplace_back(idxs[p]);
            dwtss.emplace_back(wtss[p]);

            const auto nv_up_f64 = moe_up_ref(xs[p], idxs[p], nv_w13, true, r, sh, false, true);
            std::vector<float> nv_up_bf16(nv_up_f64.size());
            for (std::size_t i = 0; i < nv_up_f64.size(); ++i) {
                nv_up_bf16[i] = round_bf16_f32(static_cast<float>(nv_up_f64[i]));
            }
            ref_nv[p] = moe_down_ref(nv_up_bf16, idxs[p], wtss[p], nv_w2, r, sh, true);

            const auto s8_x_q = quant_dequant_q8_1(xs[p], sh.hidden);
            const auto s8_up_f64 = moe_up_ref(s8_x_q, idxs[p], s8_w13, true, r, sh, true, true);
            std::vector<float> s8_up_bf16(s8_up_f64.size());
            for (std::size_t i = 0; i < s8_up_f64.size(); ++i) {
                s8_up_bf16[i] = static_cast<float>(s8_up_f64[i]);
            }
            const auto s8_up_q = quant_dequant_q8_1(s8_up_bf16, sh.inter);
            ref_s8[p] = moe_down_ref(s8_up_q, idxs[p], wtss[p], s8_w2, r, sh, true);
        }

        auto pattern_of = [&](int layer) -> int {
            return (layer * 3 + (layer / k_patterns)) % k_patterns;
        };

        const auto wb = moe::workspace_bytes(pol, r, 0, sh);
        const std::size_t shared_bytes =
            std::max(moe::nvfp4_bf16tc_scratch_bytes(r, sh), wb.scratch_bytes);
        DeviceArray<uint8_t> d_shared_scratch(shared_bytes);
        DeviceArray<uint32_t> d_shared_counters(
            std::max<std::size_t>(wb.counter_bytes / sizeof(uint32_t), 256u));
        d_shared_counters.zero(stream);
        const moe::Workspace shared_ws{d_shared_scratch.get(), d_shared_scratch.bytes(),
                                       d_shared_counters.get(), d_shared_counters.bytes()};

        const std::size_t nv_slot_elems = sz(r, sh.top_k, sh.hidden);
        DeviceArray<float> d_nv_all(static_cast<std::size_t>(k_layers) * nv_slot_elems);
        d_nv_all.poison_nan(stream);
        capture_and_run_once(stream, [&] {
            for (int l = 0; l < k_layers; ++l) {
                const int p = pattern_of(l);
                const float* slots_dev = moe::up_down_nvfp4_slots(
                    dxs[p].get(), r, didxs[p].get(), dwtss[p].get(), ex_nv, shared_ws, pol, stream,
                    sh);
                CUDA_CHECK(cudaMemcpyAsync(
                    d_nv_all.get() + static_cast<std::size_t>(l) * nv_slot_elems, slots_dev,
                    nv_slot_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            }
        });
        const auto h_nv_all = d_nv_all.download();

        double nv_max_err = 0.0;
        bool nv_ok = true;
        for (int l = 0; l < k_layers; ++l) {
            const int p = pattern_of(l);
            const std::size_t base = static_cast<std::size_t>(l) * nv_slot_elems;
            std::vector<float> reduced(sz(r, sh.hidden), 0.0f);
            for (int mi = 0; mi < r; ++mi) {
                for (int c = 0; c < sh.hidden; ++c) {
                    float acc = 0.0f;
                    for (int k = 0; k < sh.top_k; ++k) {
                        const float v = h_nv_all[base + sz(mi * sh.top_k + k, sh.hidden) + sz(c)];
                        if (!std::isfinite(v)) nv_ok = false;
                        acc += v;
                    }
                    reduced[sz(mi, sh.hidden) + sz(c)] = round_bf16_f32(acc);
                }
            }
            const double err = rel_l2(reduced, ref_nv[p]);
            nv_max_err = std::max(nv_max_err, err);
            if (!std::isfinite(err) || err > 0.005) nv_ok = false;
        }

        const std::size_t s8_out_elems = sz(r, sh.hidden);
        DeviceArray<float> d_s8_all(static_cast<std::size_t>(k_layers) * s8_out_elems);
        DeviceArray<uint16_t> d_s8_act(sz(r, sh.top_k, sh.inter));
        d_s8_all.poison_nan(stream);
        capture_and_run_once(stream, [&] {
            for (int l = 0; l < k_layers; ++l) {
                const int p = pattern_of(l);
                float* const layer_dst =
                    d_s8_all.get() + static_cast<std::size_t>(l) * s8_out_elems;
                if (moe::supports_fused_s8tc_decode(ex_s8, r, sh)) {
                    moe::up_down_s8tc(dxs[p].get(), r, didxs[p].get(), dwtss[p].get(), ex_s8,
                                      nullptr, nullptr, layer_dst, nullptr, nullptr, shared_ws, pol,
                                      stream, sh, nullptr);
                } else {
                    moe::up(dxs[p].get(), r, didxs[p].get(), ex_s8, d_s8_act.get(), pol, stream, sh,
                            nullptr, &shared_ws);
                    moe::down(d_s8_act.get(), r, didxs[p].get(), dwtss[p].get(), ex_s8, nullptr,
                              nullptr, layer_dst, nullptr, shared_ws, pol, stream, sh);
                }
            }
        });
        const auto h_s8_all = d_s8_all.download();

        double s8_max_err = 0.0;
        bool s8_ok = true;
        for (int l = 0; l < k_layers; ++l) {
            const int p = pattern_of(l);
            const std::size_t base = static_cast<std::size_t>(l) * s8_out_elems;
            std::vector<float> layer_out(h_s8_all.begin() + static_cast<std::ptrdiff_t>(base),
                                         h_s8_all.begin() +
                                             static_cast<std::ptrdiff_t>(base + s8_out_elems));
            for (float v : layer_out) {
                if (!std::isfinite(v)) s8_ok = false;
            }
            const double err = rel_l2(layer_out, ref_s8[p]);
            s8_max_err = std::max(s8_max_err, err);
            if (!std::isfinite(err) || err > 0.005) s8_ok = false;
        }

        const bool step_ok = nv_ok && s8_ok;
        ok &= step_ok;
        std::printf(
            "%s multilayer_pdl_graph_40L R=%d pdl=%d: nvfp4_max_rel_l2=%.5f s8tc_max_rel_l2=%.5f\n",
            step_ok ? "PASS" : "FAIL", r, int(pol.pdl), nv_max_err, s8_max_err);
    }
    return ok;
}

bool test_nvfp4_bf16tc_epilogues_lora_and_limits(const GpuContext& ctx, Rng& rng) {
    const Stream stream = ctx.stream.get();
    const moe::LaunchPolicy pol = nn::moe_policy(ctx.facts, ctx.paths);
    moe::Shape base_sh = nn::moe_shape(ModelConfig::qwen4_35b_a3b());
    const ExpertMatrix w13 =
        make_expert_matrix(rng, 2 * base_sh.inter, base_sh.hidden, weights::ExpertFormat::nvfp4,
                           0.03);
    const ExpertMatrix w2 =
        make_expert_matrix(rng, base_sh.hidden, base_sh.inter, weights::ExpertFormat::nvfp4, 0.03);

    bool ok = true;
    for (int r : {1, 8, 20}) {
        const std::vector<int32_t> idx = make_routing(rng, r, base_sh.top_k, k_e_alloc);
        const std::vector<float> wts = rand_uniform_vec(rng, sz(r, base_sh.top_k), 0.2, 1.3);
        const std::vector<float> x = randn_bf16(rng, sz(r, base_sh.hidden), 0.6);
        const std::vector<float> act_in = randn_bf16(rng, sz(r, base_sh.top_k, base_sh.inter), 0.6);
        const std::vector<float> y_sh = rand_uniform_vec(rng, sz(r, base_sh.hidden), -0.8, 0.8);
        const std::vector<float> dst_init = rand_uniform_vec(rng, sz(r, base_sh.hidden), -1.0, 1.0);
        const std::vector<float> scale_tok = rand_uniform_vec(rng, sz(r), 0.3, 1.7);
        const std::vector<float> gate_tok = rand_uniform_vec(rng, sz(r), -2.0, 2.0);
        const std::vector<float> gate_elem = rand_uniform_vec(rng, sz(r, base_sh.hidden), -2.0, 2.0);

        std::vector<float2> h_delta(sz(r, base_sh.top_k, base_sh.inter));
        for (float2& v : h_delta) {
            v.x = static_cast<float>(rng.normal() * 0.4);
            v.y = static_cast<float>(rng.normal() * 0.4);
        }

        DeviceArray<uint16_t> dx(to_bf16(x));
        DeviceArray<uint16_t> dact_in(to_bf16(act_in));
        DeviceArray<uint16_t> dact_out(sz(r, base_sh.top_k, base_sh.inter));
        DeviceArray<int32_t> didx(idx);
        DeviceArray<float> dwts(wts);
        DeviceArray<float2> ddelta(h_delta);
        DeviceArray<float> dy_sh(y_sh);
        DeviceArray<float> dscale(scale_tok);
        DeviceArray<float> dgate_tok(gate_tok);
        DeviceArray<float> dgate_elem(gate_elem);
        DeviceArray<float> dout(sz(r, base_sh.hidden));

        DeviceArray<uint8_t> dws(moe::nvfp4_bf16tc_scratch_bytes(r, base_sh));
        moe::Workspace ws{dws.get(), dws.bytes(), nullptr, 0};

        for (bool split : {false, true}) {
            const weights::Expert ex = make_expert_desc(
                w13, w2, split ? weights::GateUpLayout::split : weights::GateUpLayout::interleaved);
            for (int mode = 0; mode < 2; ++mode) {
                moe::Shape sh = base_sh;
                sh.softcap_act = (mode == 0);
                sh.swiglu_limit = (mode == 1) ? 3.5f : 0.0f;

                dact_out.poison_nan(stream);
                moe::up_nvfp4_bf16tc(dx.get(), r, didx.get(), ex, dact_out.get(), &ws, pol, stream,
                                     sh, ddelta.get());
                ctx.sync();
                const auto got = bf16_download(dact_out);

                std::vector<double> ref(sz(r, sh.top_k, sh.inter), 0.0);
                for (int mi = 0; mi < r; ++mi) {
                    for (int k = 0; k < sh.top_k; ++k) {
                        const int sl = mi * sh.top_k + k;
                        const int e = idx[sz(sl)];
                        for (int j = 0; j < sh.inter; ++j) {
                            const int gr = e * 2 * sh.inter + (split ? j : 2 * j);
                            const int ur = e * 2 * sh.inter + (split ? (sh.inter + j) : (2 * j + 1));
                            double gv = 0.0;
                            double uv = 0.0;
                            for (int c = 0; c < sh.hidden; ++c) {
                                const double xv = x[sz(mi, sh.hidden) + sz(c)];
                                gv += static_cast<double>(w13.decoded_exact[sz(gr, sh.hidden) + sz(c)]) * xv;
                                uv += static_cast<double>(w13.decoded_exact[sz(ur, sh.hidden) + sz(c)]) * xv;
                            }
                            const float2 dg = h_delta[sz(sl, sh.inter) + sz(j)];
                            const float gf = round_bf16_f32(static_cast<float>(gv) + dg.x);
                            const float uf = round_bf16_f32(static_cast<float>(uv) + dg.y);
                            double act_v = 0.0;
                            if (sh.softcap_act) {
                                const double sig = 1.0 / (1.0 + std::exp(-static_cast<double>(gf)));
                                act_v = (std::tanh(gf * 0.25) * 4.0 * sig) *
                                        (std::tanh(uf * 0.04) * 25.0);
                            } else {
                                const double gc = std::min(static_cast<double>(gf),
                                                           static_cast<double>(sh.swiglu_limit));
                                const double uc = std::clamp(static_cast<double>(uf),
                                                             -static_cast<double>(sh.swiglu_limit),
                                                             static_cast<double>(sh.swiglu_limit));
                                act_v = (gc / (1.0 + std::exp(-gc))) * uc;
                            }
                            ref[sz(sl, sh.inter) + sz(j)] = act_v;
                        }
                    }
                }
                const double err = rel_l2(got, ref);
                const bool pass = std::isfinite(err) && err <= 0.005;
                ok &= pass;
                std::printf("%s nvfp4_bf16tc_lora %s/%s R=%d: rel_l2=%.5f\n",
                            pass ? "PASS" : "FAIL", split ? "split" : "interleaved",
                            mode == 0 ? "softcap" : "limit3.5", r, err);
            }
        }

        const weights::Expert ex = make_expert_desc(w13, w2, weights::GateUpLayout::split);
        const auto ref_down_raw = moe_down_ref(act_in, idx, wts, w2, r, base_sh, true);

        dout.poison_nan(stream);
        moe::down_nvfp4_bf16tc(dact_in.get(), r, didx.get(), dwts.get(), ex, nullptr, nullptr,
                               dout.get(), nullptr, nullptr, ws, pol, stream, base_sh, dy_sh.get());
        ctx.sync();
        const auto got_store_sh = dout.download();
        std::vector<double> ref_store_sh(sz(r, base_sh.hidden), 0.0);
        for (std::size_t i = 0; i < ref_store_sh.size(); ++i) {
            ref_store_sh[i] = round_bf16_f32(static_cast<float>(ref_down_raw[i]) + y_sh[i]);
        }
        const double err_sh = rel_l2(got_store_sh, ref_store_sh);

        DeviceArray<float> ddst_res(dst_init);
        moe::down_nvfp4_bf16tc_residual(dact_in.get(), r, didx.get(), dwts.get(), ex,
                                        ddst_res.get(), dy_sh.get(), dscale.get(), ws, pol, stream,
                                        base_sh);
        ctx.sync();
        const auto got_res = ddst_res.download();
        std::vector<double> ref_res(sz(r, base_sh.hidden), 0.0);
        for (int mi = 0; mi < r; ++mi) {
            for (int c = 0; c < base_sh.hidden; ++c) {
                const std::size_t i = sz(mi, base_sh.hidden) + sz(c);
                ref_res[i] =
                    dst_init[i] + scale_tok[sz(mi)] * (ref_down_raw[i] + static_cast<double>(y_sh[i]));
            }
        }
        const double err_res = rel_l2(got_res, ref_res);

        DeviceArray<float> ddst_gt(dst_init);
        moe::down_nvfp4_bf16tc_sigmoid_gate(dact_in.get(), r, didx.get(), dwts.get(), ex,
                                            ddst_gt.get(), dy_sh.get(), dgate_tok.get(), true, ws,
                                            pol, stream, base_sh);
        DeviceArray<float> ddst_ge(dst_init);
        moe::down_nvfp4_bf16tc_sigmoid_gate(dact_in.get(), r, didx.get(), dwts.get(), ex,
                                            ddst_ge.get(), nullptr, dgate_elem.get(), false, ws,
                                            pol, stream, base_sh);
        ctx.sync();
        const auto got_gt = ddst_gt.download();
        const auto got_ge = ddst_ge.download();
        std::vector<double> ref_gt(sz(r, base_sh.hidden), 0.0);
        std::vector<double> ref_ge(sz(r, base_sh.hidden), 0.0);
        for (int mi = 0; mi < r; ++mi) {
            const double gt = 1.0 / (1.0 + std::exp(-static_cast<double>(gate_tok[sz(mi)])));
            for (int c = 0; c < base_sh.hidden; ++c) {
                const std::size_t i = sz(mi, base_sh.hidden) + sz(c);
                const double ge = 1.0 / (1.0 + std::exp(-static_cast<double>(gate_elem[i])));
                ref_gt[i] = dst_init[i] + gt * (ref_down_raw[i] + static_cast<double>(y_sh[i]));
                ref_ge[i] = dst_init[i] + ge * ref_down_raw[i];
            }
        }
        const double err_gt = rel_l2(got_gt, ref_gt);
        const double err_ge = rel_l2(got_ge, ref_ge);

        const bool ep_ok = (err_sh <= 0.005 && err_res <= 0.005 && err_gt <= 0.005 && err_ge <= 0.005);
        ok &= ep_ok;
        std::printf(
            "%s nvfp4_bf16tc_epilogues R=%d: store_sh=%.5f res=%.5f sig_tok=%.5f sig_elem=%.5f\n",
            ep_ok ? "PASS" : "FAIL", r, err_sh, err_res, err_gt, err_ge);

        {
            constexpr int k_hc = 4;
            const auto hc_init_f = rand_uniform_vec(rng, sz(r, k_hc, base_sh.hidden), -1.0, 1.0);
            const auto hc_inj = rand_uniform_vec(rng, sz(r, k_hc), 0.1, 1.2);
            const auto y_sh_bf_f = randn_bf16(rng, sz(r, base_sh.hidden), 0.7);
            const auto sg_bf_f = randn_bf16(rng, sz(r), 1.5);
            std::vector<float> hc_init_bf_f(hc_init_f.size());
            for (std::size_t i = 0; i < hc_init_f.size(); ++i) {
                hc_init_bf_f[i] = round_bf16_f32(hc_init_f[i]);
            }

            DeviceArray<uint16_t> dhc_bf(to_bf16(hc_init_bf_f));
            DeviceArray<float> dhc_inj(hc_inj);
            DeviceArray<uint16_t> dy_sh_bf(to_bf16(y_sh_bf_f));
            DeviceArray<uint16_t> dsg_bf(to_bf16(sg_bf_f));
            moe::HcWrite hc_bf{};
            hc_bf.hc_state = dhc_bf.get();
            hc_bf.hc_inject = dhc_inj.get();
            hc_bf.y_shared = dy_sh_bf.get();
            hc_bf.shared_gate = dsg_bf.get();
            hc_bf.hc_count = k_hc;
            hc_bf.state_is_f32 = false;
            hc_bf.y_shared_is_f32 = false;
            hc_bf.shared_gate_is_f32 = false;
            moe::down_nvfp4_bf16tc_hc_write(dact_in.get(), r, didx.get(), dwts.get(), ex, hc_bf, ws,
                                            pol, stream, base_sh);

            DeviceArray<float> dhc_f32(hc_init_f);
            moe::HcWrite hc_f32{};
            hc_f32.hc_state = dhc_f32.get();
            hc_f32.hc_inject = dhc_inj.get();
            hc_f32.y_shared = dy_sh.get();
            hc_f32.shared_gate = nullptr;
            hc_f32.hc_count = k_hc;
            hc_f32.state_is_f32 = true;
            hc_f32.y_shared_is_f32 = true;
            hc_f32.shared_gate_is_f32 = false;
            moe::down_nvfp4_bf16tc_hc_write(dact_in.get(), r, didx.get(), dwts.get(), ex, hc_f32,
                                            ws, pol, stream, base_sh);
            ctx.sync();

            const auto got_hc_bf = bf16_download(dhc_bf);
            const auto got_hc_f32 = dhc_f32.download();
            std::vector<double> ref_hc_bf(sz(r, k_hc, base_sh.hidden), 0.0);
            std::vector<double> ref_hc_f32(sz(r, k_hc, base_sh.hidden), 0.0);
            for (int mi = 0; mi < r; ++mi) {
                const double sg = 1.0 / (1.0 + std::exp(-static_cast<double>(sg_bf_f[sz(mi)])));
                for (int s = 0; s < k_hc; ++s) {
                    const double inj = hc_inj[sz(mi, k_hc) + sz(s)];
                    for (int c = 0; c < base_sh.hidden; ++c) {
                        const std::size_t tc = sz(mi, base_sh.hidden) + sz(c);
                        const std::size_t out_i = sz(mi * k_hc + s, base_sh.hidden) + sz(c);
                        const float val_bf =
                            round_bf16_f32(static_cast<float>(ref_down_raw[tc] + sg * y_sh_bf_f[tc]));
                        ref_hc_bf[out_i] = round_bf16_f32(
                            static_cast<float>(hc_init_bf_f[out_i] + inj * val_bf));
                        const double val_f32 = ref_down_raw[tc] + static_cast<double>(y_sh[tc]);
                        ref_hc_f32[out_i] = hc_init_f[out_i] + inj * val_f32;
                    }
                }
            }
            const double err_hc_bf = rel_l2(got_hc_bf, ref_hc_bf);
            const double err_hc_f32 = rel_l2(got_hc_f32, ref_hc_f32);
            const bool hc_ok = std::isfinite(err_hc_bf) && err_hc_bf <= 0.005 &&
                               std::isfinite(err_hc_f32) && err_hc_f32 <= 0.005;
            ok &= hc_ok;
            std::printf("%s nvfp4_bf16tc_hc_write R=%d: bf16=%.5f f32=%.5f\n",
                        hc_ok ? "PASS" : "FAIL", r, err_hc_bf, err_hc_f32);
        }
    }

    {
        constexpr int k_r = 20;
        constexpr int k_act = 16;
        constexpr int k_hc = 4;
        const weights::Expert ex = make_expert_desc(w13, w2, weights::GateUpLayout::split);
        std::vector<int32_t> idx = make_routing(rng, k_r, base_sh.top_k, k_e_alloc);
        for (int mi = k_act; mi < k_r; ++mi) {
            for (int k = 0; k < base_sh.top_k; ++k) idx[sz(mi, base_sh.top_k) + sz(k)] = -1;
        }
        const auto wts = rand_uniform_vec(rng, sz(k_r, base_sh.top_k), 0.2, 1.2);
        const auto x = randn_bf16(rng, sz(k_r, base_sh.hidden), 0.6);
        const auto act_in = randn_bf16(rng, sz(k_r, base_sh.top_k, base_sh.inter), 0.6);
        const auto hc_init = rand_uniform_vec(rng, sz(k_r, k_hc, base_sh.hidden), -0.5, 0.5);
        const auto hc_inj = rand_uniform_vec(rng, sz(k_r, k_hc), 0.2, 1.0);
        const auto y_sh = rand_uniform_vec(rng, sz(k_r, base_sh.hidden), -0.5, 0.5);

        DeviceArray<uint16_t> dx(to_bf16(x));
        DeviceArray<uint16_t> dact_out(sz(k_r, base_sh.top_k, base_sh.inter));
        DeviceArray<uint16_t> dact_in(to_bf16(act_in));
        DeviceArray<int32_t> didx(idx);
        DeviceArray<float> dwts(wts);
        DeviceArray<float> dout(sz(k_r, base_sh.hidden));
        DeviceArray<float> dslots(sz(k_r, base_sh.top_k, base_sh.hidden));
        DeviceArray<float> dhc(hc_init);
        DeviceArray<float> dhc_inj(hc_inj);
        DeviceArray<float> dy_sh(y_sh);
        DeviceArray<uint8_t> dws(moe::nvfp4_bf16tc_scratch_bytes(k_r, base_sh));
        moe::Workspace ws{dws.get(), dws.bytes(), nullptr, 0};

        dact_out.poison_nan(stream);
        dout.poison_nan(stream);
        dslots.zero(stream);
        moe::up_nvfp4_bf16tc(dx.get(), k_r, didx.get(), ex, dact_out.get(), &ws, pol, stream,
                             base_sh);
        moe::down_nvfp4_bf16tc(dact_in.get(), k_r, didx.get(), dwts.get(), ex, nullptr, nullptr,
                               dout.get(), nullptr, nullptr, ws, pol, stream, base_sh);
        moe::down_nvfp4_bf16tc_slots(dact_in.get(), k_r, didx.get(), dwts.get(), ex, dslots.get(),
                                     ws, pol, stream, base_sh);
        moe::HcWrite hc{};
        hc.hc_state = dhc.get();
        hc.hc_inject = dhc_inj.get();
        hc.y_shared = dy_sh.get();
        hc.hc_count = k_hc;
        hc.state_is_f32 = true;
        hc.y_shared_is_f32 = true;
        moe::down_nvfp4_bf16tc_hc_write(dact_in.get(), k_r, didx.get(), dwts.get(), ex, hc, ws, pol,
                                        stream, base_sh);
        ctx.sync();

        const auto got_up = bf16_download(dact_out);
        const auto got_dn = dout.download();
        const auto got_sl = dslots.download();
        const auto got_hc = dhc.download();
        std::vector<int32_t> idx_act(idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>(sz(k_act, base_sh.top_k)));
        std::vector<float> x_act(x.begin(), x.begin() + static_cast<std::ptrdiff_t>(sz(k_act, base_sh.hidden)));
        std::vector<float> act_act(act_in.begin(), act_in.begin() + static_cast<std::ptrdiff_t>(sz(k_act, base_sh.top_k, base_sh.inter)));
        std::vector<float> wts_act(wts.begin(), wts.begin() + static_cast<std::ptrdiff_t>(sz(k_act, base_sh.top_k)));
        const auto ref_up = moe_up_ref(x_act, idx_act, w13, true, k_act, base_sh, false, true);
        const auto ref_dn = moe_down_ref(act_act, idx_act, wts_act, w2, k_act, base_sh, true);

        std::vector<float> got_up_act(got_up.begin(),
                                      got_up.begin() + static_cast<std::ptrdiff_t>(sz(k_act, base_sh.top_k, base_sh.inter)));
        std::vector<float> got_dn_act(got_dn.begin(),
                                      got_dn.begin() + static_cast<std::ptrdiff_t>(sz(k_act, base_sh.hidden)));
        const double up_err = rel_l2(got_up_act, ref_up);
        const double dn_err = rel_l2(got_dn_act, ref_dn);
        bool pad_ok = true;
        for (std::size_t i = sz(k_act, base_sh.hidden); i < got_dn.size(); ++i) {
            if (got_dn[i] != 0.0f) pad_ok = false;
        }
        for (std::size_t i = sz(k_act, base_sh.top_k, base_sh.hidden); i < got_sl.size(); ++i) {
            if (got_sl[i] != 0.0f) pad_ok = false;
        }
        for (int mi = k_act; mi < k_r; ++mi) {
            for (int s = 0; s < k_hc; ++s) {
                for (int c = 0; c < base_sh.hidden; ++c) {
                    const std::size_t tc = sz(mi, base_sh.hidden) + sz(c);
                    const std::size_t oi = sz(mi * k_hc + s, base_sh.hidden) + sz(c);
                    const double want = hc_init[oi] + static_cast<double>(hc_inj[sz(mi, k_hc) + sz(s)]) * y_sh[tc];
                    if (std::fabs(static_cast<double>(got_hc[oi]) - want) > 1e-4) pad_ok = false;
                }
            }
        }
        const bool pass = pad_ok && std::isfinite(up_err) && up_err <= 0.005 &&
                          std::isfinite(dn_err) && dn_err <= 0.005;
        ok &= pass;
        std::printf("%s nvfp4_bf16tc_padded_neg1 R=20: up=%.5f dn=%.5f pad_ok=%d\n",
                    pass ? "PASS" : "FAIL", up_err, dn_err, int(pad_ok));
    }
    return ok;
}

bool test_wave2a_moe_suite(const GpuContext& ctx, Rng& rng, bool fast) {
    using F = weights::ExpertFormat;
    using G = weights::GateUpLayout;
    bool ok = true;
    const Stream stream = ctx.stream.get();
    const moe::LaunchPolicy pol = nn::moe_policy(ctx.facts, ctx.paths);

    {
        const moe::Shape sh_bad{256, 128, 8, 2, false};
        SEPPIA_TEST_CHECK(!moe::wgemm_q8_supported(F::q6_k, G::nongated, true, pol, sh_bad));
        SEPPIA_TEST_CHECK(!moe::wgemm_q8_supported(F::q8_0, G::nongated, true, pol, sh_bad));
        const moe::Shape sh_k_bad{192, 128, 8, 2, false};
        SEPPIA_TEST_CHECK(!moe::wgemm_q8_supported(F::q8_0, G::interleaved, true, pol, sh_k_bad));
        SEPPIA_TEST_CHECK(!moe::wgemm_q8_supported(F::q3_k, G::interleaved, true, pol, sh_k_bad));
        weights::Expert null_ex{};
        null_ex.w13_format = F::q6_k;
        null_ex.gate_up = G::split;
        moe::RouteWork empty_w{};
        empty_w.shape = sh_bad;
        SEPPIA_TEST_THROWS(
            moe::wgemm_gate_up_q8(null_ex, nullptr, nullptr, 16, empty_w, nullptr, pol, stream),
            std::runtime_error);
    }

    for (F fmt : {F::q6_k, F::q8_0, F::iq4_nl, F::q3_k}) {
        const moe::Shape sh{2048, 512, 256, 8, false};
        weights::Expert ex{};
        alignas(16) uint8_t d0[64]{};
        ex.w13 = d0;
        ex.w2 = d0;
        ex.w13_format = fmt;
        ex.w2_format = fmt;
        ex.gate_up = G::split;
        nn::MoE mod{};
        mod.experts = ex;
        mod.facts = &ctx.facts;
        mod.paths = &ctx.paths;
        mod.shape = sh;
        nn::Ctx mc = nn::Ctx::measure();
        const int tok = 64;
        const auto wb = mod.workspace_bytes(1, tok);
        DeviceArray<uint8_t> d_ws(std::max<std::size_t>(wb.scratch_bytes, 256));
        const moe::Workspace ws{d_ws.get(), d_ws.bytes(), nullptr, 0};
        const nn::Tensor<const __nv_bfloat16> tx{nullptr, tok, sh.hidden};
        const nn::Tensor<__nv_bfloat16> tout{nullptr, tok, sh.hidden};
        const float dummy_r = 0.0f;
        mod.prefill(mc, tx, &dummy_r, tout, ws);
        const std::size_t bf16_w_bytes =
            static_cast<std::size_t>(sh.experts) * 2u * sh.inter * sh.hidden * 2u;
        SEPPIA_TEST_CHECK(mc.peak_bytes < bf16_w_bytes / 4u);
    }

    {
        struct Q8Case {
            F fmt;
            G layout;
            int hidden;
            int inter;
            int tokens;
            bool softcap;
            bool s8tc;
            bool subnormal;
        };
        const std::vector<Q8Case> cases =
            fast ? std::vector<Q8Case>{
                       {F::q8_0, G::interleaved, 384, 128, 17, false, false, true},
                       {F::iq4_nl, G::split, 384, 128, 33, true, false, false},
                       {F::q6_k, G::split, 768, 256, 64, false, false, false},
                       {F::q3_k, G::interleaved, 768, 256, 33, true, false, false},
                       {F::q3_k, G::split, 512, 256, 64, false, true, false},
                       {F::q3_k, G::interleaved, 512, 256, 64, true, true, false},
                   }
                 : std::vector<Q8Case>{
                       {F::q8_0, G::interleaved, 384, 128, 1, false, false, true},
                       {F::q8_0, G::split, 2048, 512, 64, true, false, false},
                       {F::iq4_nl, G::interleaved, 384, 128, 17, false, false, false},
                       {F::iq4_nl, G::split, 256, 128, 137, true, false, false},
                       {F::q6_k, G::interleaved, 768, 256, 32, false, false, true},
                       {F::q6_k, G::split, 2048, 512, 513, true, false, false},
                       {F::q3_k, G::interleaved, 768, 256, 33, false, false, false},
                       {F::q3_k, G::split, 2048, 512, 64, true, false, false},
                       {F::q3_k, G::split, 512, 256, 64, false, true, false},
                       {F::q3_k, G::interleaved, 512, 256, 64, true, true, false},
                   };
        for (const Q8Case& tc : cases) {
            const moe::Shape sh{tc.hidden, tc.inter, k_e_alloc, 4, tc.softcap};
            SEPPIA_TEST_CHECK(moe::wgemm_q8_supported(tc.fmt, tc.layout, true, pol, sh));
            SEPPIA_TEST_CHECK(moe::wgemm_q8_supported(tc.fmt, G::interleaved, false, pol, sh));
            const ExpertMatrix w13 = make_expert_matrix(rng, 2 * sh.inter, sh.hidden, tc.fmt, 0.03);
            const ExpertMatrix w2 = make_expert_matrix(rng, sh.hidden, sh.inter, tc.fmt, 0.03);
            DeviceArray<uint8_t> w13_p, w2_p;
            weights::Expert ex = make_expert_desc(w13, w2, tc.layout);
            if (tc.s8tc) {
                w13_p = DeviceArray<uint8_t>(w13.codes->download());
                w2_p = DeviceArray<uint8_t>(w2.codes->download());
                moe::repack_s8tc_inplace(w13_p.get(), k_e_alloc, 2 * sh.inter, sh.hidden, tc.fmt,
                                         stream);
                moe::repack_s8tc_inplace(w2_p.get(), k_e_alloc, sh.hidden, sh.inter, tc.fmt,
                                         stream);
                ex.w13 = w13_p.get();
                ex.w2 = w2_p.get();
                ex.w13_layout = weights::ExpertLayout::s8tc_16x256;
                ex.w2_layout = weights::ExpertLayout::s8tc_16x256;
            }
            PrefillSetup pf(ctx, rng, pol, sh, tc.tokens, true);
            if (tc.subnormal) {
                std::vector<float> xs = pf.x;
                for (int h = 0; h < sh.hidden; ++h) xs[h] = (h & 1) ? 0.0f : 1e-40f;
                pf.x = xs;
                pf.d_x = DeviceArray<uint16_t>(to_bf16(xs));
            }
            const int pairs = tc.tokens * sh.top_k;
            DeviceArray<int8_t> d_xi(sz(tc.tokens, sh.hidden)), d_ai(sz(pairs, sh.inter));
            DeviceArray<float> d_xds(sz(tc.tokens, sh.hidden / 32) * 2),
                d_ads(sz(pairs, sh.inter / 32) * 2);
            moe::quantize_q8(pf.d_x.get(), tc.tokens, sh.hidden, d_xi.get(), d_xds.get(), stream);
            moe::wgemm_gate_up_q8(ex, d_xi.get(), d_xds.get(), tc.tokens, pf.work, pf.d_act.get(),
                                  pol, stream);
            moe::quantize_q8(pf.d_act.get(), pairs, sh.inter, d_ai.get(), d_ads.get(), stream);
            moe::wgemm_down_q8(ex, d_ai.get(), d_ads.get(), tc.tokens, pf.work, pf.d_down.get(),
                               pol, stream);
            ctx.sync();

            const auto idx = pf.d_idx.download(), pos = pf.pos_of();
            const auto act_g = bf16_download(pf.d_act), down_g = bf16_download(pf.d_down);
            const bool split = (tc.layout == G::split);
            std::vector<double> act_ref, dn_ref;
            std::vector<float> act_got, dn_got;
            for (int t = 0; t < tc.tokens; t += std::max(1, tc.tokens / 8)) {
                for (int k = 0; k < sh.top_k; ++k) {
                    const int dst = t * sh.top_k + k, pp = pos[sz(dst)], e = idx[sz(dst)];
                    std::vector<double> act_row(sz(sh.inter));
                    for (int i = 0; i < sh.inter; ++i) {
                        const int gr = split ? i : (2 * i);
                        const int ur = split ? (sh.inter + i) : (2 * i + 1);
                        const float* grow = &w13.decoded[sz(e * 2 * sh.inter + gr, sh.hidden)];
                        const float* urow = &w13.decoded[sz(e * 2 * sh.inter + ur, sh.hidden)];
                        double g = 0.0, u = 0.0;
                        for (int h = 0; h < sh.hidden; ++h) {
                            const double xv = pf.x[sz(t, sh.hidden) + sz(h)];
                            g += static_cast<double>(grow[h]) * xv;
                            u += static_cast<double>(urow[h]) * xv;
                        }
                        if (tc.softcap) {
                            act_row[sz(i)] =
                                (std::tanh(g * 0.25) * 4.0 * sigmoid_f64(g)) *
                                (std::tanh(u * 0.04) * 25.0);
                        } else {
                            act_row[sz(i)] = silu_f64(g) * u;
                        }
                        act_ref.push_back(act_row[sz(i)]);
                        act_got.push_back(act_g[sz(pp, sh.inter) + sz(i)]);
                    }
                    for (int c = 0; c < sh.hidden; c += 16) {
                        const float* drow = &w2.decoded[sz(e * sh.hidden + c, sh.inter)];
                        double y = 0.0;
                        for (int i = 0; i < sh.inter; ++i) {
                            y += static_cast<double>(drow[i]) * act_row[sz(i)];
                        }
                        dn_ref.push_back(y);
                        dn_got.push_back(down_g[sz(dst, sh.hidden) + sz(c)]);
                    }
                }
            }
            const double l2_a = rel_l2(act_got, act_ref), l2_d = rel_l2(dn_got, dn_ref);
            const double bar = (tc.fmt == F::q8_0) ? 0.015 : 0.025;
            const bool pass = std::isfinite(l2_a) && std::isfinite(l2_d) && l2_a < bar && l2_d < bar;
            if (!pass) {
                std::fprintf(stderr, "FAIL wave2a wgemm_q8 fmt=%d s8tc=%d T=%d up=%.5f dn=%.5f\n",
                             int(tc.fmt), int(tc.s8tc), tc.tokens, l2_a, l2_d);
            }
            ok &= pass;
        }
    }

    {
        const moe::Shape sh256{512, 256, 256, 8, false};
        const moe::Shape sh512{512, 256, 512, 8, false};
        const ExpertMatrix w13 = make_expert_matrix(rng, 2 * sh256.inter, sh256.hidden, F::iq4_xs, 0.03);
        const ExpertMatrix w2 = make_expert_matrix(rng, sh256.hidden, sh256.inter, F::iq4_xs, 0.03);
        DeviceArray<uint8_t> w13_p(w13.codes->download()), w2_p(w2.codes->download());
        moe::repack_s8tc_inplace(w13_p.get(), k_e_alloc, 2 * sh256.inter, sh256.hidden, F::iq4_xs, stream);
        moe::repack_s8tc_inplace(w2_p.get(), k_e_alloc, sh256.hidden, sh256.inter, F::iq4_xs, stream);
        weights::Expert ex = make_expert_desc(w13, w2, G::split);
        ex.w13 = w13_p.get();
        ex.w2 = w2_p.get();
        ex.w13_layout = weights::ExpertLayout::s8tc_16x256;
        ex.w2_layout = weights::ExpertLayout::s8tc_16x256;

        SEPPIA_TEST_CHECK(!moe::supports_fused_s8tc_decode(ex, 65, sh256));
        weights::Expert ex_ng = ex;
        ex_ng.gate_up = G::nongated;
        SEPPIA_TEST_CHECK(!moe::supports_fused_s8tc_decode(ex_ng, 32, sh256));

        for (const moe::Shape& sh : {sh256, sh512}) {
            for (int m : {33, 48, 64}) {
                SEPPIA_TEST_CHECK(moe::supports_fused_s8tc_decode(ex, m, sh));
                const std::vector<float> x = randn_bf16(rng, sz(m, sh.hidden), 0.5);
                const std::vector<float> wts = rand_uniform_vec(rng, sz(m, sh.top_k), 0.1, 0.4);
                std::vector<int32_t> idx(sz(m, sh.top_k));
                for (int t = 0; t < m; ++t) {
                    for (int k = 0; k < sh.top_k; ++k) {
                        if (k == 0) idx[sz(t, sh.top_k) + k] = 0;
                        else if (t == m - 1 && k == sh.top_k - 1) idx[sz(t, sh.top_k) + k] = -1;
                        else idx[sz(t, sh.top_k) + k] = (t * 3 + k) % k_e_alloc;
                    }
                }
                std::vector<float2> delta(sz(m, sh.top_k, sh.inter));
                for (auto& d : delta) d = make_float2(0.02f, -0.02f);

                DeviceArray<uint16_t> dx(to_bf16(x));
                DeviceArray<int32_t> didx(idx);
                DeviceArray<float> dwts(wts), dout_eager(sz(m, sh.hidden)), dout_graph(sz(m, sh.hidden));
                DeviceArray<float2> ddelta(delta);
                const std::size_t s8_bytes = moe::s8tc_decode_scratch_bytes(m, sh);
                DeviceArray<uint8_t> dws(s8_bytes);
                const moe::Workspace ws{dws.get(), dws.bytes(), nullptr, 0};

                if (m == 33 && sh.experts == 256) {
                    DeviceArray<float> dcw(sz(sh.hidden, 4));
                    SEPPIA_TEST_THROWS(
                        moe::up_down_s8tc(dx.get(), m, didx.get(), dwts.get(), ex, dcw.get(),
                                          dcw.get(), dout_eager.get(), nullptr, nullptr, ws, pol,
                                          stream, sh),
                        std::runtime_error);
                }

                moe::up_down_s8tc(dx.get(), m, didx.get(), dwts.get(), ex, nullptr, nullptr,
                                  dout_eager.get(), nullptr, nullptr, ws, pol, stream, sh,
                                  ddelta.get());
                cuda::Graph gr;
                gr.capture(stream, [&] {
                    moe::up_down_s8tc(dx.get(), m, didx.get(), dwts.get(), ex, nullptr, nullptr,
                                      dout_graph.get(), nullptr, nullptr, ws, pol, stream, sh,
                                      ddelta.get());
                });
                gr.instantiate(stream);
                gr.launch(stream);
                ctx.sync();

                const auto eager = dout_eager.download();
                const auto graphed = dout_graph.download();
                SEPPIA_TEST_CHECK(eager == graphed);

                std::vector<double> ref(sz(m, sh.hidden), 0.0);
                for (int t = 0; t < m; ++t) {
                    for (int k = 0; k < sh.top_k; ++k) {
                        const int e = idx[sz(t, sh.top_k) + k];
                        if (e < 0) continue;
                        std::vector<double> act(sz(sh.inter));
                        for (int i = 0; i < sh.inter; ++i) {
                            const float* gr_r = &w13.decoded[sz(e * 2 * sh.inter + i, sh.hidden)];
                            const float* ur_r =
                                &w13.decoded[sz(e * 2 * sh.inter + sh.inter + i, sh.hidden)];
                            double g = delta[sz(t, sh.top_k, sh.inter) + sz(k, sh.inter) + i].x;
                            double u = delta[sz(t, sh.top_k, sh.inter) + sz(k, sh.inter) + i].y;
                            for (int h = 0; h < sh.hidden; ++h) {
                                g += static_cast<double>(gr_r[h]) * x[sz(t, sh.hidden) + h];
                                u += static_cast<double>(ur_r[h]) * x[sz(t, sh.hidden) + h];
                            }
                            act[sz(i)] = silu_f64(g) * u;
                        }
                        const double w = wts[sz(t, sh.top_k) + k];
                        for (int h = 0; h < sh.hidden; ++h) {
                            const float* dr_r = &w2.decoded[sz(e * sh.hidden + h, sh.inter)];
                            double acc = 0.0;
                            for (int i = 0; i < sh.inter; ++i) acc += static_cast<double>(dr_r[i]) * act[sz(i)];
                            ref[sz(t, sh.hidden) + h] += acc * w;
                        }
                    }
                }
                const double err = rel_l2(eager, ref);
                SEPPIA_TEST_CHECK(std::isfinite(err) && err < 0.02);
            }
        }
    }

    {
        auto pack_split_q8_dense = [&](int rows, int cols, DeviceArray<uint8_t>& dq,
                                       DeviceArray<uint16_t>& ds,
                                       std::vector<float>& decoded) -> weights::Dense {
            const ExpertMatrix em = make_expert_matrix(rng, rows, cols, F::q8_0, 0.03);
            decoded.assign(em.decoded.begin(), em.decoded.begin() + sz(rows, cols));
            const auto raw = em.codes->download();
            const int nb = cols / 32;
            std::vector<uint8_t> q(sz(rows, cols));
            std::vector<uint16_t> sc(sz(rows, nb));
            for (int r = 0; r < rows; ++r) {
                for (int b = 0; b < nb; ++b) {
                    const uint8_t* blk = raw.data() + (sz(r, nb) + sz(b)) * std::size_t{34};
                    std::memcpy(&sc[sz(r, nb) + sz(b)], blk, 2);
                    std::memcpy(&q[sz(r, cols) + sz(b) * 32u], blk + 2, 32);
                }
            }
            dq = DeviceArray<uint8_t>(q);
            ds = DeviceArray<uint16_t>(sc);
            weights::Dense w{};
            w.data = dq.get();
            w.scales = ds.get();
            w.rows = rows;
            w.cols = cols;
            w.format = weights::DenseFormat::q8_0;
            w.layout = weights::DenseLayout::row_major;
            return w;
        };

        const moe::Shape sh{512, 512, 64, 4, false};
        for (F rfmt : {F::iq4_xs, F::q4_k, F::q2_k, F::q3_k}) {
            const ExpertMatrix rw13 = make_expert_matrix(rng, 2 * sh.inter, sh.hidden, rfmt, 0.03);
            const ExpertMatrix rw2 = make_expert_matrix(rng, sh.hidden, sh.inter, rfmt, 0.03);
            DeviceArray<uint8_t> rw13_p(rw13.codes->download()), rw2_p(rw2.codes->download());
            moe::repack_s8tc_inplace(rw13_p.get(), k_e_alloc, 2 * sh.inter, sh.hidden, rfmt, stream);
            moe::repack_s8tc_inplace(rw2_p.get(), k_e_alloc, sh.hidden, sh.inter, rfmt, stream);
            weights::Expert ex = make_expert_desc(rw13, rw2, G::split);
            ex.w13 = rw13_p.get();
            ex.w2 = rw2_p.get();
            ex.w13_layout = weights::ExpertLayout::s8tc_16x256;
            ex.w2_layout = weights::ExpertLayout::s8tc_16x256;

            const std::vector<int> sh_inters =
                (rfmt == F::iq4_xs) ? std::vector<int>{256, 512, 768} : std::vector<int>{512};
            for (int sh_inter : sh_inters) {
                DeviceArray<uint8_t> dq_g, dq_u, dq_d;
                DeviceArray<uint16_t> ds_g, ds_u, ds_d;
                std::vector<float> dec_g, dec_u, dec_d;
                const weights::Dense wg = pack_split_q8_dense(sh_inter, sh.hidden, dq_g, ds_g, dec_g);
                const weights::Dense wu = pack_split_q8_dense(sh_inter, sh.hidden, dq_u, ds_u, dec_u);
                const weights::Dense wd = pack_split_q8_dense(sh.hidden, sh_inter, dq_d, ds_d, dec_d);

                const std::vector<int> ms =
                    (rfmt == F::iq4_xs && sh_inter == 512) ? std::vector<int>{1, 2, 4, 7, 8}
                                                           : std::vector<int>{1, 4};
                for (int m : ms) {
                    const std::vector<float> x = randn_bf16(rng, sz(m, sh.hidden), 0.5);
                    const std::vector<float> wts = rand_uniform_vec(rng, sz(m, sh.top_k), 0.1, 0.3);
                    for (bool all_inactive : {false, true}) {
                        if (all_inactive && !(rfmt == F::iq4_xs && m == 4 && sh_inter == 512)) {
                            continue;
                        }
                        std::vector<int32_t> idx =
                            all_inactive ? std::vector<int32_t>(sz(m, sh.top_k), -1)
                                         : make_routing(rng, m, sh.top_k, k_e_alloc);
                        DeviceArray<uint16_t> dx(to_bf16(x));
                        DeviceArray<int32_t> didx(idx);
                        DeviceArray<float> dwts(wts);
                        DeviceArray<uint16_t> d_sh_out(sz(m, sh.hidden));

                        const std::size_t n_part = sz(m, sh.top_k, sh.hidden);
                        const std::size_t ws_b = moe::s8tc_decode_scratch_bytes(m, sh, sh_inter);
                        DeviceArray<uint8_t> ws_ref(ws_b), ws_sh(ws_b);
                        ws_ref.zero(stream);
                        ws_sh.zero(stream);
                        const moe::Workspace wv_ref{ws_ref.get(), ws_ref.bytes(), nullptr, 0};
                        const moe::Workspace wv_sh{ws_sh.get(), ws_sh.bytes(), nullptr, 0};

                        moe::SharedExpert shared{
                            .gate = wg, .up = wu, .down = wd, .out_bf16 = d_sh_out.get()};
                        const float* p_sh = moe::up_down_s8tc_slots(
                            dx.get(), m, didx.get(), dwts.get(), ex, wv_sh, pol, stream, sh,
                            nullptr, nullptr, nullptr, &shared);
                        if (m >= 2) {
                            const float* p_ref = moe::up_down_s8tc_slots(
                                dx.get(), m, didx.get(), dwts.get(), ex, wv_ref, pol, stream, sh,
                                nullptr, nullptr, nullptr, nullptr);
                            ctx.sync();
                            std::vector<float> h_ref(n_part), h_sh(n_part);
                            CUDA_CHECK(cudaMemcpy(h_ref.data(), p_ref, n_part * sizeof(float),
                                                  cudaMemcpyDeviceToHost));
                            CUDA_CHECK(cudaMemcpy(h_sh.data(), p_sh, n_part * sizeof(float),
                                                  cudaMemcpyDeviceToHost));
                            SEPPIA_TEST_CHECK(
                                std::memcmp(h_ref.data(), h_sh.data(), n_part * sizeof(float)) == 0);
                        } else {
                            ctx.sync();
                            std::vector<float> h_sh(n_part);
                            CUDA_CHECK(cudaMemcpy(h_sh.data(), p_sh, n_part * sizeof(float),
                                                  cudaMemcpyDeviceToHost));
                            std::vector<float> routed_sum(sz(sh.hidden), 0.0f);
                            for (int k = 0; k < sh.top_k; ++k) {
                                for (int h = 0; h < sh.hidden; ++h) {
                                    routed_sum[sz(h)] += h_sh[sz(k, sh.hidden) + h];
                                }
                            }
                            std::vector<double> r_ref(sz(sh.hidden), 0.0);
                            for (int k = 0; k < sh.top_k; ++k) {
                                const int e = idx[sz(k)];
                                if (e < 0) continue;
                                std::vector<double> act(sz(sh.inter));
                                for (int i = 0; i < sh.inter; ++i) {
                                    const float* gr_r =
                                        &rw13.decoded[sz(e * 2 * sh.inter + i, sh.hidden)];
                                    const float* ur_r =
                                        &rw13.decoded[sz(e * 2 * sh.inter + sh.inter + i, sh.hidden)];
                                    double g = 0.0, u = 0.0;
                                    for (int h = 0; h < sh.hidden; ++h) {
                                        g += static_cast<double>(gr_r[h]) * x[sz(h)];
                                        u += static_cast<double>(ur_r[h]) * x[sz(h)];
                                    }
                                    act[sz(i)] = silu_f64(g) * u;
                                }
                                for (int h = 0; h < sh.hidden; ++h) {
                                    const float* dr_r = &rw2.decoded[sz(e * sh.hidden + h, sh.inter)];
                                    double acc = 0.0;
                                    for (int i = 0; i < sh.inter; ++i) {
                                        acc += static_cast<double>(dr_r[i]) * act[sz(i)];
                                    }
                                    r_ref[sz(h)] += acc * wts[sz(k)];
                                }
                            }
                            const double r_err = rel_l2(routed_sum, r_ref);
                            SEPPIA_TEST_CHECK(std::isfinite(r_err) && r_err < 0.05);
                        }

                        const auto got_sh = bf16_download(d_sh_out);
                        std::vector<double> sh_ref(sz(m, sh.hidden), 0.0);
                        for (int t = 0; t < m; ++t) {
                            std::vector<double> act(sz(sh_inter));
                            for (int i = 0; i < sh_inter; ++i) {
                                double g = 0.0, u = 0.0;
                                for (int h = 0; h < sh.hidden; ++h) {
                                    const double xv = x[sz(t, sh.hidden) + h];
                                    g += static_cast<double>(dec_g[sz(i, sh.hidden) + h]) * xv;
                                    u += static_cast<double>(dec_u[sz(i, sh.hidden) + h]) * xv;
                                }
                                act[sz(i)] = silu_f64(g) * u;
                            }
                            for (int h = 0; h < sh.hidden; ++h) {
                                double acc = 0.0;
                                for (int i = 0; i < sh_inter; ++i) {
                                    acc += static_cast<double>(dec_d[sz(h, sh_inter) + i]) * act[sz(i)];
                                }
                                sh_ref[sz(t, sh.hidden) + h] = acc;
                            }
                        }
                        const double sh_err = rel_l2(got_sh, sh_ref);
                        SEPPIA_TEST_CHECK(std::isfinite(sh_err) && sh_err < 0.015);

                        if (rfmt == F::iq4_xs && m == 4 && sh_inter == 512 && !all_inactive) {
                            cuda::Graph gr;
                            gr.capture(stream, [&] {
                                (void)moe::up_down_s8tc_slots(dx.get(), m, didx.get(), dwts.get(),
                                                              ex, wv_sh, pol, stream, sh, nullptr,
                                                              nullptr, nullptr, &shared);
                            });
                            gr.instantiate(stream);
                            for (int rep = 0; rep < 5; ++rep) gr.launch(stream);
                            ctx.sync();
                            SEPPIA_TEST_CHECK(bf16_download(d_sh_out) == got_sh);
                        }
                    }
                }
            }
        }
    }
    std::printf("PASS test_wave2a_moe_suite (fast=%d)\n", int(fast));
    return ok;
}

int main(int argc, char** argv) {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    const bool fast = (argc > 1 && std::strcmp(argv[1], "--fast") == 0);
    return seppia::test::run("kernels_moe_experts", [&] {
        using F = weights::ExpertFormat;
        using G = weights::GateUpLayout;
        GpuContext ctx;
        if (env_enabled("SEPPIA_MOE_PREFILL_BENCH")) { run_prefill_wgemm_bench(ctx); return; }
        if (env_enabled("SEPPIA_MOE_BENCH")) { run_moe_bench(ctx); return; }
        if (env_enabled("SEPPIA_MOE_WAVE4_BENCH")) { run_wave4_bench(ctx); return; }
        if (fast) {
            Rng w2a_rng(202612182ULL);
            SEPPIA_TEST_CHECK(test_wave2a_moe_suite(ctx, w2a_rng, true));
            return;
        }
        auto run_nvfp4_suite = [&]() {
            Rng nv_rng(20261215);
            return test_nvfp4_mma_atom_120a(ctx) && test_quantize_nvfp4_120a(ctx, nv_rng) &&
                   test_prefill_moe_nvfp4_120a(ctx, nv_rng) &&
                   test_moe_nvfp4_fp16tc_outlier_and_spills(ctx, nv_rng) &&
                   test_nvfp4_bf16tc_epilogues_lora_and_limits(ctx, nv_rng) &&
                   test_nvfp4_and_s8tc_multilayer_pdl_graph_parity(ctx, nv_rng);
        };
        if (env_enabled("SEPPIA_MOE_NVFP4_ONLY")) { SEPPIA_TEST_CHECK(run_nvfp4_suite()); return; }
        if (env_enabled("SEPPIA_MOE_S8TC_ONLY")) {
            Rng s8tc_rng(20261215);
            SEPPIA_TEST_CHECK(test_moe_s8tc_suite(ctx, s8tc_rng));
            return;
        }

        Rng rng(1152);
        Rng wave2a_rng(202612182ULL);
        bool ok = test_wave2a_moe_suite(ctx, wave2a_rng, false);
        ok &= run_nvfp4_suite();

        const ExpertMatrix w13_nv = make_expert_matrix(rng, 2 * k_i, k_h, F::nvfp4, 0.03),
                           w2_nv = make_expert_matrix(rng, k_h, k_i, F::nvfp4, 0.03),
                           w13_mx = make_expert_matrix(rng, 2 * k_i, k_h, F::mxfp8, 0.03),
                           w2_mx = make_expert_matrix(rng, k_h, k_i, F::mxfp8, 0.03),
                           w13_bf = make_expert_matrix(rng, 2 * k_i, k_h, F::bf16, 0.03),
                           w2_bf = make_expert_matrix(rng, k_h, k_i, F::bf16, 0.03),
                           w13_q4k = make_expert_matrix(rng, 2 * k_i, k_h, F::q4_k, 0.03),
                           w2_q80 = make_expert_matrix(rng, k_h, k_i, F::q8_0, 0.03);

        for (const ExpertMatrix* m : {&w13_nv, &w2_nv, &w13_mx, &w2_mx}) ok &= test_dequant(ctx, *m);
        for (int m : {1, 3, 4, 8}) {
            ok &= test_decode_up_down(ctx, rng, w13_nv, w2_nv, G::interleaved, m, gpu::MoeDownPath::split_k);
            ok &= test_decode_up_down(ctx, rng, w13_mx, w2_mx, G::interleaved, m, gpu::MoeDownPath::fused_persistent);
        }
        {
            Rng rng_spec(20261211);
            for (int sms : {82, 128, 188}) {
                ok &= test_decode_up_down(ctx, rng_spec, w13_nv, w2_nv, G::interleaved, 1, gpu::MoeDownPath::split_k, sms);
                for (int m : {1, 2}) ok &= test_decode_up_down(ctx, rng_spec, w13_mx, w2_mx, G::interleaved, m, gpu::MoeDownPath::fused_persistent, sms);
            }
            for (int m : {2, 6}) {
                ok &= test_decode_up_down(ctx, rng_spec, w13_nv, w2_nv, G::interleaved, m, gpu::MoeDownPath::split_k);
                ok &= test_decode_up_down(ctx, rng_spec, w13_mx, w2_mx, G::interleaved, m, gpu::MoeDownPath::fused_persistent);
            }
            if (ctx.facts.has_block_scaled_mma) {
                Rng rng_odr(20261215);
                for (auto mp : {gpu::MoeMmaPath::block_scaled_120a, gpu::MoeMmaPath::bf16_dequant}) {
                    ok &= test_decode_up_down(ctx, rng_odr, w13_nv, w2_nv, G::interleaved, 3, gpu::MoeDownPath::split_k, 0, mp);
                }
            }
        }
        {
            constexpr moe::Shape k_q4 = nn::moe_shape(ModelConfig::qwen4_35b_a3b());
            const ExpertMatrix q4_iq13 = make_expert_matrix(rng, 2 * k_q4.inter, k_q4.hidden, F::iq4_xs, 0.03),
                               q4_q42 = make_expert_matrix(rng, k_q4.hidden, k_q4.inter, F::q4_k, 0.03),
                               q4_q413 = make_expert_matrix(rng, 2 * k_q4.inter, k_q4.hidden, F::q4_k, 0.03),
                               q4_iq2 = make_expert_matrix(rng, k_q4.hidden, k_q4.inter, F::iq4_xs, 0.03);
            for (int m : {1, 4, 8}) {
                ok &= test_qwen4_decode_up_down(ctx, rng, q4_iq13, q4_q42, G::split, m);
                ok &= test_qwen4_decode_up_down(ctx, rng, q4_q413, q4_iq2, G::interleaved, m);
            }
            Rng kq_rng(20261206);
            const ExpertMatrix q5_13 = make_expert_matrix(kq_rng, 2 * k_q4.inter, k_q4.hidden, F::q5_k, 0.03),
                               q5_2 = make_expert_matrix(kq_rng, k_q4.hidden, k_q4.inter, F::q5_k, 0.03),
                               q6_13 = make_expert_matrix(kq_rng, 2 * k_q4.inter, k_q4.hidden, F::q6_k, 0.03),
                               q6_2 = make_expert_matrix(kq_rng, k_q4.hidden, k_q4.inter, F::q6_k, 0.03);
            for (int m : {1, 4, 8}) {
                ok &= test_qwen4_decode_up_down(ctx, kq_rng, q5_13, q6_2, G::split, m);
                ok &= test_qwen4_decode_up_down(ctx, kq_rng, q6_13, q5_2, G::interleaved, m);
            }
            ok &= test_qwen4_cached_kquant(ctx, kq_rng, q5_13, q6_2, G::split);
            ok &= test_qwen4_cached_kquant(ctx, kq_rng, q6_13, q5_2, G::interleaved);
            {
                Rng q23_rng(20261231);
                const ExpertMatrix q2_13 = make_expert_matrix(q23_rng, 2 * k_q4.inter, k_q4.hidden, F::q2_k, 0.03),
                                   q2_2 = make_expert_matrix(q23_rng, k_q4.hidden, k_q4.inter, F::q2_k, 0.03),
                                   q3_13 = make_expert_matrix(q23_rng, 2 * k_q4.inter, k_q4.hidden, F::q3_k, 0.03),
                                   q3_2 = make_expert_matrix(q23_rng, k_q4.hidden, k_q4.inter, F::q3_k, 0.03);
                for (int m : {1, 4}) {
                    ok &= test_qwen4_decode_up_down(ctx, q23_rng, q2_13, q3_2, G::split, m);
                    ok &= test_qwen4_decode_up_down(ctx, q23_rng, q3_13, q2_2, G::interleaved, m);
                    ok &= test_qwen4_decode_up_down(ctx, q23_rng, q4_iq13, q2_2, G::split, m);
                    ok &= test_qwen4_decode_up_down(ctx, q23_rng, q3_13, q4_q42, G::split, m);
                }
                for (int t : {32}) {
                    ok &= test_arbitrary_prefill(ctx, q23_rng, k_q4, q2_13, q3_2, G::split, t);
                    ok &= test_arbitrary_prefill(ctx, q23_rng, k_q4, q3_13, q2_2, G::interleaved, t);
                    ok &= test_arbitrary_prefill(ctx, q23_rng, k_q4, q4_iq13, q2_2, G::split, t);
                }
            }
            Rng fp8_rng(20261214), nv4_rng(20261216), s8tc_rng(20261215);
            ok &= test_fp8_block_suite(ctx, fp8_rng);
            ok &= test_qwen4_nvfp4_suite(ctx, nv4_rng);
            ok &= test_moe_s8tc_suite(ctx, s8tc_rng);
        }

        ok &= test_decode_up_down(ctx, rng, w13_bf, w2_bf, G::interleaved, 3, gpu::MoeDownPath::fused_persistent);
        ok &= test_decode_up_down(ctx, rng, w13_q4k, w2_q80, G::interleaved, 3, gpu::MoeDownPath::split_k);
        ok &= test_decode_up_down(ctx, rng, w13_q4k, w2_q80, G::split, 3, gpu::MoeDownPath::fused_persistent);

        for (int t : {9, 200, 600}) ok &= test_prefill_moe(ctx, rng, w13_nv, w2_nv, G::interleaved, t);
        ok &= test_prefill_moe(ctx, rng, w13_mx, w2_mx, G::interleaved, 200);
        ok &= test_prefill_moe(ctx, rng, w13_bf, w2_bf, G::interleaved, 64);
        for (G g : {G::interleaved, G::split}) ok &= test_prefill_moe(ctx, rng, w13_q4k, w2_q80, g, 64);
        ok &= test_prefill_moe(ctx, rng, w13_nv, w2_nv, G::interleaved, 400);
        ok &= test_prefill_moe(ctx, rng, w13_mx, w2_mx, G::interleaved, 400);

        for (int t : {9, 200, 600}) {
            ok &= test_prefill_moe_quant(ctx, rng, w13_nv, w2_nv, t, PrefillQuant::fp8);
            ok &= test_prefill_moe_quant(ctx, rng, w13_nv, w2_nv, t, PrefillQuant::int8);
            ok &= test_prefill_moe_quant(ctx, rng, w13_mx, w2_mx, t, PrefillQuant::int8);
            if (t >= 200) ok &= test_prefill_moe_quant(ctx, rng, w13_mx, w2_mx, t, PrefillQuant::fp8);
        }
        {
            Rng q8_rng(20261204);
            constexpr moe::Shape k_q4 = nn::moe_shape(ModelConfig::qwen4_35b_a3b());
            const ExpertMatrix iq13 = make_expert_matrix(q8_rng, 2 * k_q4.inter, k_q4.hidden, F::iq4_xs, 0.03),
                               q42 = make_expert_matrix(q8_rng, k_q4.hidden, k_q4.inter, F::q4_k, 0.03),
                               q413 = make_expert_matrix(q8_rng, 2 * k_q4.inter, k_q4.hidden, F::q4_k, 0.03),
                               iq2 = make_expert_matrix(q8_rng, k_q4.hidden, k_q4.inter, F::iq4_xs, 0.03),
                               q513 = make_expert_matrix(q8_rng, 2 * k_q4.inter, k_q4.hidden, F::q5_k, 0.03),
                               q52 = make_expert_matrix(q8_rng, k_q4.hidden, k_q4.inter, F::q5_k, 0.03),
                               q613 = make_expert_matrix(q8_rng, 2 * k_q4.inter, k_q4.hidden, F::q6_k, 0.03),
                               q62 = make_expert_matrix(q8_rng, k_q4.hidden, k_q4.inter, F::q6_k, 0.03);
            for (int t : {9, 200, 600}) ok &= test_prefill_moe_q8(ctx, q8_rng, iq13, q42, G::split, t);
            for (int t : {64, 200}) ok &= test_prefill_moe_q8(ctx, q8_rng, q413, iq2, G::interleaved, t);
            for (int t : {16, 64, 200, 600}) {
                ok &= test_prefill_moe_q8(ctx, q8_rng, q513, q62, G::split, t);
                ok &= test_prefill_moe_q8(ctx, q8_rng, q613, q52, G::interleaved, t);
            }
        }
        {
            Rng arb_rng(20261207);
            ok &= test_arbitrary_route_topk_combine(ctx, arb_rng);
            ok &= test_topk_nonfinite(ctx);
            auto run_arb = [&](const moe::Shape& sh, G layout, std::initializer_list<F> fmts,
                               bool conv_on_bf16 = false, double sd = 0.03) {
                for (F fmt : fmts) {
                    const ExpertMatrix w13 = make_expert_matrix(arb_rng, 2 * sh.inter, sh.hidden, fmt, sd),
                                       w2 = make_expert_matrix(arb_rng, sh.hidden, sh.inter, fmt, sd);
                    ok &= test_arbitrary_decode(ctx, arb_rng, sh, w13, w2, layout, 1);
                    ok &= test_arbitrary_decode(ctx, arb_rng, sh, w13, w2, layout, 4, conv_on_bf16 && fmt == F::bf16);
                    ok &= test_arbitrary_prefill(ctx, arb_rng, sh, w13, w2, layout, 64);
                }
            };
            run_arb({1536, 768, 32, 4, false}, G::interleaved, {F::bf16, F::int8, F::fp8, F::nvfp4, F::mxfp8}, true);
            run_arb({3072, 1024, 64, 6, true}, G::interleaved, {F::bf16, F::int8, F::fp8, F::nvfp4});
            run_arb({1024, 512, 16, 2, false}, G::split, {F::bf16, F::nvfp4, F::fp8_block});
            for (G layout : {G::split, G::interleaved}) {
                run_arb({1024, 512, 16, 2, false}, layout, {F::q4_k, F::q5_k, F::q6_k, F::iq4_nl, F::iq4_xs}, false, 0.003);
            }
            for (G layout : {G::split, G::interleaved}) {
                run_arb({1024, 512, 16, 2, false}, layout, {F::q2_k, F::q3_k}, false, 0.003);
            }
        }
        SEPPIA_TEST_CHECK(ok);
    });
}
