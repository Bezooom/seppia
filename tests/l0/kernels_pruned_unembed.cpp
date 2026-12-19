#include "l0_quant_helpers.h"

#include "core/graph.h"
#include "core/safetensors.h"
#include "kernels/dense/dense.h"
#include "kernels/head/head.h"
#include "kernels/head/pruned_unembed.h"
#include "models/inkling2/arch.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string_view>
#include <vector>

using namespace seppia;
using namespace seppia::kernels;
using namespace seppia::test::l0;

namespace {

constexpr int k_hidden = seppia::models::inkling2::k_hidden;

std::filesystem::path find_model_safetensors() {
    const char* env = std::getenv("SEPPIA_MODEL_PATH");
    if (env == nullptr || env[0] == '\0') return {};
    return std::filesystem::path(env) / "model-00001-of-00001.safetensors";
}

struct PrunedHarness {
    DeviceArray<uint8_t> idx_buf;
    DeviceArray<uint8_t> ws_buf;
    DeviceArray<uint8_t> hws_scratch;
    DeviceArray<uint32_t> hws_cnt;
    DeviceArray<float> ref_logits;
    DeviceArray<int32_t> ref_out;
    DeviceArray<int32_t> got_out;
    DeviceArray<int32_t> got_topk_ids;
    DeviceArray<float> got_topk_vals;
    DeviceArray<head::pruned::Stats> stats_dev;
    int rows = 0;
    int cols = 0;

    PrunedHarness(int rows_, int cols_, bool with_head = true, int max_m = 8)
        : idx_buf(head::pruned::index_bytes(rows_, cols_).total_bytes),
          ws_buf(head::pruned::workspace_bytes(max_m, rows_)),
          hws_scratch(with_head ? head::workspace_bytes(max_m).scratch_bytes : 0),
          hws_cnt(with_head ? head::workspace_bytes(max_m).counter_bytes / sizeof(uint32_t) : 0),
          ref_logits(with_head ? sz(max_m, rows_) : 0),
          ref_out(with_head ? max_m : 0),
          got_out(max_m),
          got_topk_ids(sz(max_m, head::pruned::k_max_top_k)),
          got_topk_vals(sz(max_m, head::pruned::k_max_top_k)),
          stats_dev(1),
          rows(rows_),
          cols(cols_) {}

    head::pruned::Index idx(int sms = 0,
                            head::pruned::MmaMode mode = head::pruned::MmaMode::b1_xor) {
        return sms > 0 ? head::pruned::bind_index(idx_buf.get(), idx_buf.bytes(), rows, cols, sms,
                                                  mode)
                       : head::pruned::bind_index(idx_buf.get(), idx_buf.bytes(), rows, cols);
    }

    head::pruned::Workspace ws() { return {ws_buf.get(), ws_buf.bytes()}; }
    head::Workspace hws() {
        return {hws_scratch.get(), hws_scratch.bytes(), hws_cnt.get(), hws_cnt.bytes()};
    }
};

struct WeightBundle {
    DeviceArray<uint8_t> data;
    DeviceArray<float> scales;
    weights::Dense desc{};
};

WeightBundle make_native_weights(const DeviceArray<uint16_t>& w_bf16_dev, int rows, int cols,
                                 weights::DenseFormat fmt, Stream stream) {
    WeightBundle b{};
    b.desc.rows = rows;
    b.desc.cols = cols;
    b.desc.format = fmt;
    if (fmt == weights::DenseFormat::bf16) {
        b.data = DeviceArray<uint8_t>(sz(rows, cols) * sizeof(uint16_t));
        CUDA_CHECK(cudaMemcpyAsync(b.data.get(), w_bf16_dev.get(), b.data.bytes(),
                                   cudaMemcpyDeviceToDevice, stream));
    } else {
        b.data = DeviceArray<uint8_t>(sz(rows, cols));
        b.scales = DeviceArray<float>(sz(rows));
        if (fmt == weights::DenseFormat::int8) {
            dense::quantize_int8_rows(w_bf16_dev.get(), rows, cols, b.data.get(), b.scales.get(),
                                      stream);
        } else {
            dense::quantize_fp8_rows(w_bf16_dev.get(), rows, cols, b.data.get(), b.scales.get(),
                                     stream);
        }
        b.desc.scales = b.scales.get();
    }
    b.desc.data = b.data.get();
    cuda::sync_setup(stream);
    return b;
}

struct SplitQ8Weight {
    DeviceArray<uint8_t> qs;
    DeviceArray<uint16_t> ds;
    weights::Dense desc{};
};

SplitQ8Weight split_q8_weight(const GpuContext& ctx, const weights::Dense& raw) {
    const std::size_t n_blk = sz(raw.rows, raw.cols / 32);
    SplitQ8Weight out{DeviceArray<uint8_t>(sz(raw.rows, raw.cols)), DeviceArray<uint16_t>(n_blk),
                      raw};
    dense::split_q8_0(raw.data, n_blk, out.qs.get(), out.ds.get(), ctx.stream.get());
    ctx.sync();
    out.desc.data = out.qs.get();
    out.desc.scales = out.ds.get();
    return out;
}

struct S8tcWeight {
    DeviceArray<uint8_t> data;
    weights::Dense desc{};
};

S8tcWeight repack_s8tc_weight(const GpuContext& ctx, const weights::Dense& raw) {
    S8tcWeight out{DeviceArray<uint8_t>(dense::s8tc_matrix_bytes(raw.format, raw.rows, raw.cols)),
                   {}};
    dense::repack_to_s8tc(raw.data, raw.format, raw.rows, raw.cols, out.data.get(),
                          ctx.stream.get());
    ctx.sync();
    out.desc.data = out.data.get();
    out.desc.rows = raw.rows;
    out.desc.cols = raw.cols;
    out.desc.format = raw.format;
    out.desc.layout = weights::DenseLayout::s8tc_16x32;
    return out;
}

void verify_topk_rows(int m, int rows, int top_k, const std::vector<float>& logits_host,
                      const std::vector<int32_t>& tk_ids, const std::vector<float>& tk_vals,
                      float rel_tol = -1.0f) {
    for (int row_i = 0; row_i < m; ++row_i) {
        std::vector<std::pair<float, int32_t>> ref_row(sz(rows));
        const float* rptr = logits_host.data() + sz(row_i, rows);
        for (int v = 0; v < rows; ++v) ref_row[sz(v)] = {(rptr[v] == 0.0f) ? 0.0f : rptr[v], v};
        std::partial_sort(ref_row.begin(), ref_row.begin() + top_k, ref_row.end(),
                          [](const auto& a, const auto& b) {
                              return a.first != b.first ? (a.first > b.first) : (a.second < b.second);
                          });
        for (int k = 0; k < top_k; ++k) {
            const std::size_t off = sz(row_i, top_k) + sz(k);
            SEPPIA_TEST_EQ(tk_ids[off], ref_row[sz(k)].second);
            const float rv_ref = ref_row[sz(k)].first;
            const float rv_got = tk_vals[off];
            if (rel_tol >= 0.0f) {
                SEPPIA_TEST_CHECK(std::fabs(rv_got - rv_ref) <=
                                  rel_tol * std::max(1.0f, std::fabs(rv_ref)));
            } else {
                const float mag = std::max(std::fabs(rv_ref), std::fabs(rv_got));
                const float ulp = (mag == 0.0f) ? 0.0f : std::ldexp(1.0f, std::ilogb(mag) - 7);
                SEPPIA_TEST_CHECK(std::fabs(rv_got - rv_ref) <= ulp);
            }
        }
    }
}

void compute_ref_logits_and_argmax(const GpuContext& ctx, int m, int rows, int cols,
                                   const std::vector<float>& w_ref,
                                   const std::vector<uint16_t>& x_bf16,
                                   const DeviceArray<uint16_t>& x_dev, const weights::Dense& w_desc,
                                   std::vector<float>& ref_logits,
                                   std::vector<int32_t>& ref_argmax) {
    ref_logits.assign(sz(m, rows), 0.0f);
    ref_argmax.assign(sz(m), 0);
    if (m <= 8) {
        for (int mi = 0; mi < m; ++mi) {
            for (int r = 0; r < rows; ++r) {
                double acc = 0.0;
                for (int c = 0; c < cols; ++c) {
                    acc += static_cast<double>(w_ref[sz(r, cols) + sz(c)]) *
                           static_cast<double>(bf16_to_f32(x_bf16[sz(mi, cols) + sz(c)]));
                }
                ref_logits[sz(mi, rows) + sz(r)] = static_cast<float>(acc);
            }
        }
    } else {
        DeviceArray<float> ref_dev(sz(m, rows));
        for (int m0 = 0; m0 < m; m0 += 8) {
            const int bm = std::min(8, m - m0);
            dense::gemv(x_dev.get() + sz(m0, cols), bm, cols, w_desc, ref_dev.get() + sz(m0, rows),
                        ctx.facts, ctx.paths, ctx.stream.get());
        }
        ctx.sync();
        ref_logits = ref_dev.download();
    }
    for (int mi = 0; mi < m; ++mi) {
        float best_v = -1e30f;
        int32_t best_r = 0;
        for (int r = 0; r < rows; ++r) {
            const float v = ref_logits[sz(mi, rows) + sz(r)];
            if (v > best_v || (v == best_v && r < best_r)) {
                best_v = v;
                best_r = r;
            }
        }
        ref_argmax[sz(mi)] = best_r;
    }
}

std::vector<float> make_boosted_queries(Rng& rng, int m, int rows, int cols,
                                        const std::vector<float>& w_ref, double noise_sd,
                                        float boost, bool zero_r0, bool tie_r0,
                                        bool tie_r1_m8 = false, bool neg_scale_r1_m4 = false) {
    std::vector<float> x(sz(m, cols), 0.0f);
    for (int r = 0; r < m; ++r) {
        if (zero_r0 && r == 0) continue;
        const std::vector<float> v = randn(rng, sz(cols), noise_sd);
        const int target = (tie_r0 && r == 0)
                               ? 77
                               : ((tie_r1_m8 && r == 1 && m == 8) ? 77 : ((r * 317 + 19) % rows));
        const bool is_neg = neg_scale_r1_m4 && r == 1 && m == 4;
        const float b = is_neg ? -5.0f : boost;
        const float sc = is_neg ? 0.01f : 1.0f;
        for (int c = 0; c < cols; ++c) {
            x[sz(r, cols) + sz(c)] = (v[sz(c)] + b * w_ref[sz(target, cols) + sz(c)]) * sc;
        }
    }
    return x;
}

std::vector<float> decode_s8tc_ref_f32(weights::DenseFormat fmt, const std::vector<uint8_t>& raw,
                                       int rows, int cols) {
    std::vector<float> out(sz(rows, cols), 0.0f);
    const std::size_t row_bytes = weights::storage_bytes(gguf_storage_of(fmt), sz(cols)).value();
    auto r16 = [](float v) { return kernels::quant_f16_to_f32(f32_to_f16(v)); };
    for (int r = 0; r < rows; ++r) {
        const uint8_t* rp = raw.data() + sz(r) * row_bytes;
        float* dst = out.data() + sz(r, cols);
        if (fmt == weights::DenseFormat::q4_k || fmt == weights::DenseFormat::q5_k) {
            const bool is_q5 = (fmt == weights::DenseFormat::q5_k);
            const std::size_t blk_sz = is_q5 ? sizeof(kernels::BlockQ5_K) : sizeof(kernels::BlockQ4_K);
            for (int b = 0; b < cols / 256; ++b) {
                kernels::BlockQ4_K b4{};
                kernels::BlockQ5_K b5{};
                if (is_q5) std::memcpy(&b5, rp + sz(b) * blk_sz, blk_sz);
                else std::memcpy(&b4, rp + sz(b) * blk_sz, blk_sz);
                const float d = kernels::quant_f16_to_f32(is_q5 ? b5.d : b4.d);
                const float dmin = kernels::quant_f16_to_f32(is_q5 ? b5.dmin : b4.dmin);
                const uint8_t* scales = is_q5 ? b5.scales : b4.scales;
                const uint8_t* qs = is_q5 ? b5.qs : b4.qs;
                for (int j = 0; j < 8; ++j) {
                    uint8_t sc = 0, mn = 0;
                    kernels::decode_k4_scale_min(j, scales, sc, mn);
                    const float ds = r16(d * static_cast<float>(sc));
                    const float ms = r16(dmin * static_cast<float>(mn));
                    const uint8_t ubit = static_cast<uint8_t>(1u << j);
                    for (int l = 0; l < 32; ++l) {
                        const uint8_t q = qs[(j >> 1) * 32 + l];
                        const int lo = (j & 1) ? (q >> 4) : (q & 0x0Fu);
                        const int hb = (is_q5 && (b5.qh[l] & ubit)) ? 16 : 0;
                        dst[b * 256 + j * 32 + l] = ds * static_cast<float>(lo + hb) - ms;
                    }
                }
            }
        } else if (fmt == weights::DenseFormat::q6_k) {
            for (int b = 0; b < cols / 256; ++b) {
                kernels::BlockQ6_K blk{};
                std::memcpy(&blk, rp + sz(b) * sizeof(blk), sizeof(blk));
                const float d = kernels::quant_f16_to_f32(blk.d);
                for (int h = 0; h < 2; ++h) {
                    for (int quad = 0; quad < 4; ++quad) {
                        const uint8_t* ql = blk.ql + h * 64 + ((quad & 1) ? 32 : 0);
                        const uint8_t* qh = blk.qh + h * 32;
                        for (int l = 0; l < 32; ++l) {
                            const float ds = r16(d * static_cast<float>(blk.scales[h * 8 + (l >> 4) + 2 * quad]));
                            const int lo = (quad >= 2) ? (ql[l] >> 4) : (ql[l] & 0x0Fu);
                            const int hi = (qh[l] >> (2 * quad)) & 3;
                            dst[b * 256 + h * 128 + quad * 32 + l] =
                                ds * static_cast<float>((lo | (hi << 4)) - 32);
                        }
                    }
                }
            }
        }
    }
    return out;
}

void run_synthetic_suite(const GpuContext& ctx, bool fast) {
    Rng rng(20261202);
    constexpr int rows = 4096;
    std::vector<float> w_host = randn(rng, sz(rows, k_hidden), 0.02);
    for (int r = 0; r < rows; ++r) {
        double nrm = 0.0;
        for (int c = 0; c < k_hidden; ++c) {
            const double v = w_host[sz(r, k_hidden) + sz(c)];
            nrm += v * v;
        }
        const float inv = static_cast<float>(1.0 / std::sqrt(nrm));
        for (int c = 0; c < k_hidden; ++c) w_host[sz(r, k_hidden) + sz(c)] *= inv;
    }
    std::copy_n(&w_host[sz(13, k_hidden)], k_hidden, &w_host[sz(77, k_hidden)]);

    DeviceArray<uint16_t> w_bf16(to_bf16(w_host));
    PrunedHarness h(rows, k_hidden);
    const auto idx_b1 = h.idx(ctx.facts.sms, head::pruned::MmaMode::b1_xor);
    const auto idx_s8 = h.idx(128, head::pruned::MmaMode::s8);
    const auto idx_s8_wide = h.idx(188, head::pruned::MmaMode::s8);

    struct CtaExpect { int sms; head::pruned::MmaMode mode; int want; };
    for (const CtaExpect& c : {CtaExpect{82, head::pruned::MmaMode::b1_xor, 164},
                               {128, head::pruned::MmaMode::b1_xor, 128},
                               {128, head::pruned::MmaMode::s8, 256},
                               {170, head::pruned::MmaMode::s8, 340},
                               {188, head::pruned::MmaMode::s8, 376}}) {
        SEPPIA_TEST_EQ(head::pruned::default_pass1_ctas(c.sms, c.mode), c.want);
    }
    SEPPIA_TEST_EQ(idx_s8.pass1_ctas, 256);
    SEPPIA_TEST_EQ(idx_s8_wide.pass1_ctas, 376);

    for (weights::DenseFormat fmt :
         {weights::DenseFormat::int8, weights::DenseFormat::fp8, weights::DenseFormat::bf16}) {
        WeightBundle wb = make_native_weights(w_bf16, rows, k_hidden, fmt, ctx.stream.get());
        head::pruned::build(wb.desc, idx_s8, ctx.stream.get());
        ctx.sync();
        const std::vector<int> m_list = fast ? std::vector<int>{1, 8} : std::vector<int>{1, 2, 3, 4, 5, 6, 7, 8};
        const std::vector<int> k_list = fast ? std::vector<int>{1, 16} : std::vector<int>{1, 8, 16, 32, 64};
        for (int m : m_list) {
            const auto x_host =
                make_boosted_queries(rng, m, rows, k_hidden, w_host, 1.0, 18.0f, m == 3, true,
                                     false, true);
            DeviceArray<uint16_t> x_dev(to_bf16(x_host));
            const head::pruned::Index& s8_cur = (m == 1 || m == 8) ? idx_s8_wide : idx_s8;
            std::vector<const head::pruned::Index*> modes{&s8_cur};
            if (ctx.facts.cc_major < 10) modes.push_back(&idx_b1);

            dense::head(x_dev.get(), m, wb.desc, h.ref_logits.get(), ctx.facts, ctx.paths,
                        ctx.stream.get());
            head::argmax(h.ref_logits.get(), m, rows, rows, h.ref_out.get(), h.hws(),
                         ctx.stream.get());
            ctx.sync();
            const auto r_vec = h.ref_out.download();

            for (const head::pruned::Index* cur : modes) {
                head::pruned::argmax(x_dev.get(), m, wb.desc, *cur, h.got_out.get(), h.ws(),
                                     ctx.stream.get(), h.stats_dev.get());
                ctx.sync();
                const auto g_vec = h.got_out.download();
                for (int i = 0; i < m; ++i) SEPPIA_TEST_EQ(g_vec[sz(i)], r_vec[sz(i)]);
            }

            dense::gemv(x_dev.get(), m, k_hidden, wb.desc, h.ref_logits.get(), ctx.facts, ctx.paths,
                        ctx.stream.get());
            ctx.sync();
            const auto logits_host = h.ref_logits.download();
            for (int top_k : k_list) {
                std::vector<int32_t> first_ids;
                std::vector<float> first_vals;
                for (const head::pruned::Index* cur : modes) {
                    head::pruned::topk(x_dev.get(), m, top_k, wb.desc, *cur, h.got_topk_ids.get(),
                                       h.got_topk_vals.get(), h.ws(), ctx.stream.get(),
                                       h.stats_dev.get());
                    ctx.sync();
                    const auto tk_ids = h.got_topk_ids.download();
                    const auto tk_vals = h.got_topk_vals.download();
                    verify_topk_rows(m, rows, top_k, logits_host, tk_ids, tk_vals);
                    if (first_ids.empty()) {
                        first_ids = tk_ids;
                        first_vals = tk_vals;
                    } else {
                        for (int i = 0; i < m * top_k; ++i) {
                            SEPPIA_TEST_EQ(first_ids[sz(i)], tk_ids[sz(i)]);
                            SEPPIA_TEST_CHECK(first_vals[sz(i)] == tk_vals[sz(i)]);
                        }
                    }
                }
            }
        }
    }
    std::printf(
        "PASS synthetic exactness (b1 + s8-MMA argmax + topk k=1,8,16,32,64, int8/fp8/bf16, M=1..8, ties, zero-vec)\n");
}

void check_pruned_argmax_and_topk(const GpuContext& ctx, const DeviceArray<uint16_t>& x_dev, int m,
                                  int rows, const weights::Dense& desc,
                                  const head::pruned::Index& idx, PrunedHarness& h,
                                  const std::vector<float>& ref_logits,
                                  const std::vector<int32_t>& ref_argmax,
                                  std::initializer_list<int> top_ks, float tol,
                                  std::vector<int32_t>* save_ids = nullptr, int save_k = -1) {
    head::pruned::argmax(x_dev.get(), m, desc, idx, h.got_out.get(), h.ws(), ctx.stream.get(),
                         h.stats_dev.get(), 0.0f);
    ctx.sync();
    const auto g_vec = h.got_out.download();
    for (int i = 0; i < m; ++i) SEPPIA_TEST_EQ(g_vec[sz(i)], ref_argmax[sz(i)]);
    for (int top_k : top_ks) {
        head::pruned::topk(x_dev.get(), m, top_k, desc, idx, h.got_topk_ids.get(),
                           h.got_topk_vals.get(), h.ws(), ctx.stream.get(), h.stats_dev.get(), false);
        ctx.sync();
        const auto p_ids = h.got_topk_ids.download();
        verify_topk_rows(m, rows, top_k, ref_logits, p_ids, h.got_topk_vals.download(), tol);
        if (save_ids && top_k == save_k) *save_ids = p_ids;
    }
}

void run_synthetic_q6k_2048_suite(const GpuContext& ctx, bool fast) {
    Rng rng(20261210);
    constexpr int rows = 4096, cols = 2048;
    const DenseMat dm = make_dense(rng, rows, cols, weights::DenseFormat::q6_k, 0.08, true, 13, 77, GgufProfile::pruned);
    const weights::Dense w_desc = dm.desc();
    const std::vector<float> w_f32 = dm.ref_f32(),
                             w_s8_f32 = decode_s8tc_ref_f32(weights::DenseFormat::q6_k, dm.raw_host, rows, cols);

    PrunedHarness h(rows, cols, false);
    const auto idx = h.idx();
    head::pruned::build(w_desc, idx, ctx.stream.get());
    ctx.sync();

    const std::vector<int> q6_m = fast ? std::vector<int>{1, 8} : std::vector<int>{1, 2, 3, 4, 5, 7, 8};
    for (int m : q6_m) {
        const auto x_bf16 = to_bf16(make_boosted_queries(rng, m, rows, cols, w_f32, 0.5, 10.0f, m == 2, true));
        DeviceArray<uint16_t> x_dev(x_bf16);
        std::vector<float> ref_logits;
        std::vector<int32_t> ref_argmax;
        compute_ref_logits_and_argmax(ctx, m, rows, cols, w_f32, x_bf16, x_dev, w_desc, ref_logits, ref_argmax);
        if (fast) {
            check_pruned_argmax_and_topk(ctx, x_dev, m, rows, w_desc, idx, h, ref_logits, ref_argmax,
                                         {1, 20}, 1e-4f);
        } else {
            check_pruned_argmax_and_topk(ctx, x_dev, m, rows, w_desc, idx, h, ref_logits, ref_argmax,
                                         {1, 8, 16, 20, 32, 64}, 1e-4f);
        }
    }
    std::printf("PASS synthetic q6_k cols=2048 exactness (pruned k=1..64, M=1,2,3,4,5,7,8)\n");

    const S8tcWeight w_s8 = repack_s8tc_weight(ctx, w_desc);
    head::pruned::build(w_s8.desc, idx, ctx.stream.get());
    ctx.sync();

    const std::vector<int> s8_m = fast ? std::vector<int>{1, 8, 32} : std::vector<int>{1, 2, 7, 8, 32, 128};
    const std::vector<int> s8_k = fast ? std::vector<int>{1, 20} : std::vector<int>{1, 20, 64};
    for (int m : s8_m) {
        const auto x_bf16 = to_bf16(make_boosted_queries(rng, m, rows, cols, w_f32, 0.5, 10.0f, false, false));
        DeviceArray<uint16_t> x_dev(x_bf16);
        std::vector<float> ref_logits;
        std::vector<int32_t> ref_argmax;
        compute_ref_logits_and_argmax(ctx, m, rows, cols, w_s8_f32, x_bf16, x_dev, w_desc, ref_logits, ref_argmax);

        std::vector<int32_t> batch8_pruned_ids, batch8_s8_ids;
        if (m <= 8) {
            head::pruned::Index idx_s8 = idx;
            idx_s8.mma_mode = head::pruned::MmaMode::s8;
            const head::pruned::Index* const modes[2] = {&idx, &idx_s8};
            for (const head::pruned::Index* cur : modes) {
                check_pruned_argmax_and_topk(ctx, x_dev, m, rows, w_s8.desc, *cur, h, ref_logits,
                                             ref_argmax, {20, 64}, 1e-4f,
                                             (m == 8 && cur == &idx) ? &batch8_pruned_ids : nullptr, 20);
            }
        }
        for (int top_k : s8_k) {
            SEPPIA_TEST_CHECK(dense::supports_s8tc_q6k_topk(w_s8.desc, m, top_k));
            const std::size_t s8_ws_b = dense::s8tc_q6k_topk_scratch_bytes(m, cols, rows, top_k);
            DeviceArray<uint8_t> s8_ws(s8_ws_b);
            DeviceArray<int32_t> out_ids(sz(m, top_k));
            DeviceArray<float> out_vals(sz(m, top_k));
            dense::s8tc_q6k_topk(x_dev.get(), m, w_s8.desc, rows, top_k, out_ids.get(),
                                 (top_k == 1) ? nullptr : out_vals.get(), s8_ws.get(), s8_ws_b,
                                 ctx.facts, ctx.paths, ctx.stream.get());
            ctx.sync();
            const auto ids_h = out_ids.download();
            const auto vals_h = out_vals.download();
            if (m == 8 && top_k == 20) batch8_s8_ids = ids_h;
            for (int row_i = 0; row_i < m; ++row_i) {
                SEPPIA_TEST_EQ(ids_h[sz(row_i, top_k)], ref_argmax[sz(row_i)]);
                for (int k = 0; top_k > 1 && k < top_k; ++k) {
                    const std::size_t off = sz(row_i, top_k) + sz(k);
                    const float s_ref = ref_logits[sz(row_i, rows) + sz(ids_h[off])];
                    SEPPIA_TEST_CHECK(std::fabs(vals_h[off] - s_ref) <= 5e-2f * std::max(1.0f, std::fabs(s_ref)));
                    if (k > 0) SEPPIA_TEST_CHECK(vals_h[off - 1] >= vals_h[off]);
                }
            }
        }
        if (m == 8) {
            constexpr int k_inv = 20;
            const std::size_t s8_ws1_b = dense::s8tc_q6k_topk_scratch_bytes(1, cols, rows, k_inv);
            DeviceArray<uint8_t> s8_ws1(s8_ws1_b);
            DeviceArray<int32_t> p1_ids(k_inv), s1_ids(k_inv);
            DeviceArray<float> p1_vals(k_inv), s1_vals(k_inv);
            for (int r = 0; r < 8; ++r) {
                DeviceArray<uint16_t> xr_dev(std::span<const uint16_t>(&x_bf16[sz(r, cols)], cols));
                head::pruned::topk(xr_dev.get(), 1, k_inv, w_s8.desc, idx, p1_ids.get(), p1_vals.get(),
                                   h.ws(), ctx.stream.get(), h.stats_dev.get(), false);
                dense::s8tc_q6k_topk(xr_dev.get(), 1, w_s8.desc, rows, k_inv, s1_ids.get(),
                                     s1_vals.get(), s8_ws1.get(), s8_ws1_b, ctx.facts, ctx.paths,
                                     ctx.stream.get());
                ctx.sync();
                const auto p1 = p1_ids.download();
                const auto s1 = s1_ids.download();
                for (int k = 0; k < k_inv; ++k) {
                    SEPPIA_TEST_EQ(p1[sz(k)], batch8_pruned_ids[sz(r, k_inv) + sz(k)]);
                    SEPPIA_TEST_EQ(s1[sz(k)], batch8_s8_ids[sz(r, k_inv) + sz(k)]);
                }
            }
        }
    }
    std::printf(
        "PASS synthetic s8tc_16x32 q6_k cols=2048 (pruned + s8tc_q6k_topk k=1,20,64 M=1,2,7,8,32,128 + M=8/1 row-invariance)\n");

    for (uint16_t bad_bf16 : {uint16_t{0x7FC0u}, uint16_t{0xFF80u}, uint16_t{0x7F80u}}) {
        for (int m : (fast ? std::vector<int>{1} : std::vector<int>{1, 8})) {
            std::vector<uint16_t> bad_x(sz(m, cols), bad_bf16);
            DeviceArray<uint16_t> bad_x_dev(bad_x);
            for (int top_k : s8_k) {
                const std::size_t s8_ws_b = dense::s8tc_q6k_topk_scratch_bytes(m, cols, rows, top_k);
                DeviceArray<uint8_t> s8_ws(s8_ws_b);
                DeviceArray<int32_t> out_ids(sz(m, top_k));
                DeviceArray<float> out_vals(sz(m, top_k));
                dense::s8tc_q6k_topk(bad_x_dev.get(), m, w_s8.desc, rows, top_k, out_ids.get(),
                                     (top_k == 1) ? nullptr : out_vals.get(), s8_ws.get(), s8_ws_b,
                                     ctx.facts, ctx.paths, ctx.stream.get());
                ctx.sync();
                const auto ids_h = out_ids.download();
                for (int32_t id : ids_h) {
                    SEPPIA_TEST_CHECK(id != 0x7FFFFFFF);
                    if (bad_bf16 == 0x7FC0u) {
                        SEPPIA_TEST_EQ(id, -1);
                    } else {
                        SEPPIA_TEST_CHECK(id == -1 || (id >= 0 && id < rows));
                    }
                }
            }
        }
    }
    std::printf("PASS adversarial NaN/Inf s8tc_q6k_topk sentinel (-1, never INT_MAX)\n");
}

void verify_pruned_exactness(const GpuContext& ctx, Rng& rng, const weights::Dense& desc,
                             const std::vector<float>& ref_w, const head::pruned::Index& idx,
                             PrunedHarness& h, float tol, bool fast = false) {
    const int rows = desc.rows, cols = desc.cols;
    head::pruned::build(desc, idx, ctx.stream.get());
    ctx.sync();
    std::size_t free_before = 0, total = 0, free_after = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_before, &total));
    head::pruned::build(desc, idx, ctx.stream.get());
    ctx.sync();
    CUDA_CHECK(cudaMemGetInfo(&free_after, &total));
    SEPPIA_TEST_CHECK((free_before > free_after ? free_before - free_after : 0) <= (4u << 20));
    SEPPIA_TEST_EQ(head::pruned::reserve_bytes(rows, cols),
                   head::pruned::index_bytes(rows, cols).total_bytes +
                       head::pruned::workspace_bytes(head::pruned::k_max_rows, rows));

    const std::vector<int> m_list = fast ? std::vector<int>{1, 8} : std::vector<int>{1, 2, 4, 8};
    for (int m : m_list) {
        const auto x_bf16 = to_bf16(make_boosted_queries(rng, m, rows, cols, ref_w, 0.5, 12.0f, m == 2, true, true));
        DeviceArray<uint16_t> x_dev(x_bf16);
        std::vector<float> ref_logits;
        std::vector<int32_t> ref_argmax;
        compute_ref_logits_and_argmax(ctx, m, rows, cols, ref_w, x_bf16, x_dev, desc, ref_logits, ref_argmax);
        if (fast) {
            check_pruned_argmax_and_topk(ctx, x_dev, m, rows, desc, idx, h, ref_logits, ref_argmax,
                                         {1, 32}, tol);
        } else {
            check_pruned_argmax_and_topk(ctx, x_dev, m, rows, desc, idx, h, ref_logits, ref_argmax,
                                         {1, 8, 32, 64}, tol);
        }
    }
}

void run_synthetic_all_formats_suite(const GpuContext& ctx, bool fast) {
    using F = weights::DenseFormat;
    Rng rng(20261215);
    constexpr int rows = 1024;
    const std::vector<int> col_list = fast ? std::vector<int>{2048} : std::vector<int>{2048, 2304};
    for (int cols : col_list) {
        PrunedHarness h(rows, cols, false);
        const auto idx = h.idx();
        for (bool with_zeros : (fast ? std::vector<bool>{true} : std::vector<bool>{false, true})) {
            const DenseMat dm = make_dense(rng, rows, cols, F::int4, 0.01, with_zeros, 13, 77, GgufProfile::pruned);
            verify_pruned_exactness(ctx, rng, dm.desc(), dm.ref_f32(), idx, h, 1e-4f, fast);
        }
        for (F fmt : {F::q4_0, F::q5_0, F::q8_0, F::q4_k, F::q5_k, F::q6_k, F::iq4_nl, F::iq4_xs,
                      F::mxfp4}) {
            const DenseMat dm = make_dense(rng, rows, cols, fmt, 0.03, true, 13, 77, GgufProfile::pruned);
            const std::vector<float> ref_w = dm.ref_f32();
            verify_pruned_exactness(ctx, rng, dm.desc(), ref_w, idx, h, 1e-4f, fast);
            if (fmt == F::q8_0) {
                const SplitQ8Weight w_sp = split_q8_weight(ctx, dm.desc());
                verify_pruned_exactness(ctx, rng, w_sp.desc, ref_w, idx, h, 1e-4f, fast);
            }
            if (head::pruned::supports_format(fmt, weights::DenseLayout::s8tc_16x32)) {
                const S8tcWeight w_s8 = repack_s8tc_weight(ctx, dm.desc());
                const bool rescaled = (fmt == F::q4_k || fmt == F::q5_k || fmt == F::q6_k);
                const std::vector<float> s8_ref =
                    rescaled ? decode_s8tc_ref_f32(fmt, dm.raw_host, rows, cols) : ref_w;
                verify_pruned_exactness(ctx, rng, w_s8.desc, s8_ref, idx, h, 1e-4f, fast);
            }
        }
    }

    DeviceArray<uint8_t> dummy(256);
    weights::Dense exl3_w{};
    exl3_w.data = dummy.get();
    exl3_w.rows = 1024;
    exl3_w.cols = 2048;
    exl3_w.format = F::exl3;
    PrunedHarness h_ex(1024, 2048, false);
    SEPPIA_TEST_CHECK(!head::pruned::supports_weights(exl3_w));
    SEPPIA_TEST_THROWS(head::pruned::build(exl3_w, h_ex.idx(), ctx.stream.get()),
                       std::runtime_error);
    std::printf(
        "PASS synthetic all-formats cols=2048+2304 (int4, q4_0, q5_0, q8_0 raw+split, q4_k, q5_k, "
        "q6_k, iq4_nl, iq4_xs, mxfp4 + all 8 s8tc_16x32 + 0B extra VRAM + exl3 reject)\n");
}

void run_real_inkling_suite(const GpuContext& ctx) {
    if (!env_enabled("SEPPIA_PRUNED_BENCH")) return;
    const std::filesystem::path model_st = find_model_safetensors();
    if (model_st.empty() || !std::filesystem::exists(model_st)) {
        std::printf("SKIP real Inkling-2-Mini bench (SEPPIA_MODEL_PATH not set or missing safetensors)\n");
        return;
    }

    safetensors::File sf(model_st);
    const auto& t = sf.require("model.llm.unembed.weight");
    const int rows = seppia::models::inkling2::k_vocab_padded;
    const int copy_rows = seppia::models::inkling2::k_vocab_unpadded;
    SEPPIA_TEST_CHECK(t.shape.size() == 2 && t.shape[0] >= copy_rows && t.shape[1] == k_hidden);

    DeviceArray<uint16_t> w_bf16(sz(rows, k_hidden));
    CUDA_CHECK(cudaMemcpy(w_bf16.get(), t.data, sz(copy_rows, k_hidden) * sizeof(uint16_t),
                          cudaMemcpyHostToDevice));

    std::vector<uint16_t> h_all_bf16;
    const char* xf_env = std::getenv("SEPPIA_PRUNED_XF_PATH");
    const std::filesystem::path xf_path =
        (xf_env != nullptr && xf_env[0] != '\0') ? std::filesystem::path(xf_env)
                                                 : std::filesystem::path{};
    if (!xf_path.empty() && std::filesystem::exists(xf_path)) {
        std::ifstream in(xf_path, std::ios::binary | std::ios::ate);
        const std::size_t bytes = static_cast<std::size_t>(in.tellg());
        in.seekg(0);
        h_all_bf16.resize(bytes / sizeof(uint16_t));
        in.read(reinterpret_cast<char*>(h_all_bf16.data()), static_cast<std::streamsize>(bytes));
    } else {
        Rng rng(9911);
        constexpr int n_syn = 32;
        std::vector<float> h_f(sz(n_syn, k_hidden));
        const auto* w_raw = reinterpret_cast<const uint16_t*>(t.data);
        for (int n = 0; n < n_syn; ++n) {
            const int tok = (n * 5413 + 77) % rows;
            for (int c = 0; c < k_hidden; ++c) {
                h_f[sz(n, k_hidden) + sz(c)] =
                    static_cast<float>(rng.normal() * 3.5) +
                    48.0f * bf16_to_f32(w_raw[sz(tok, k_hidden) + sz(c)]);
            }
        }
        h_all_bf16 = to_bf16(h_f);
    }
    const int n_vecs = static_cast<int>(h_all_bf16.size() / k_hidden);
    SEPPIA_TEST_CHECK(n_vecs >= 8);

    PrunedHarness h(rows, k_hidden);
    const auto idx = h.idx();
    cuda::Event ev0 = cuda::Event::create(0);
    cuda::Event ev1 = cuda::Event::create(0);
    std::printf("Inkling-2-Mini real unembed: rows=%d cols=%d n_hidden=%d index=%.1f MiB ws=%.1f MiB\n",
                rows, k_hidden, n_vecs, static_cast<double>(h.idx_buf.bytes()) / (1024.0 * 1024.0),
                static_cast<double>(h.ws_buf.bytes()) / (1024.0 * 1024.0));

    for (weights::DenseFormat fmt :
         {weights::DenseFormat::int8, weights::DenseFormat::fp8, weights::DenseFormat::bf16}) {
        WeightBundle wb = make_native_weights(w_bf16, rows, k_hidden, fmt, ctx.stream.get());
        const float build_ms = event_elapsed_us(ev0, ev1, ctx.stream.get(), [&] {
            head::pruned::build(wb.desc, idx, ctx.stream.get());
        }) / 1000.0f;
        auto run_ref = [&](const DeviceArray<uint16_t>& x_dev, int m) {
            dense::head(x_dev.get(), m, wb.desc, h.ref_logits.get(), ctx.facts, ctx.paths, ctx.stream.get());
            head::argmax(h.ref_logits.get(), m, rows, rows, h.ref_out.get(), h.hws(), ctx.stream.get());
        };
        auto run_pr = [&](const DeviceArray<uint16_t>& x_dev, int m, head::pruned::Stats* st = nullptr) {
            head::pruned::argmax(x_dev.get(), m, wb.desc, idx, h.got_out.get(), h.ws(), ctx.stream.get(), st);
        };

        int mismatches = 0;
        double sum_s2 = 0.0, sum_s3 = 0.0, sum_s4 = 0.0;
        for (int n = 0; n < n_vecs; ++n) {
            DeviceArray<uint16_t> x_dev(std::span<const uint16_t>(&h_all_bf16[sz(n, k_hidden)], k_hidden));
            run_ref(x_dev, 1);
            run_pr(x_dev, 1, h.stats_dev.get());
            ctx.sync();
            const auto st = h.stats_dev.download()[0];
            sum_s2 += static_cast<double>(st.surv2_rows) / rows;
            sum_s3 += static_cast<double>(st.surv3_rows) / rows;
            sum_s4 += static_cast<double>(st.surv4_rows) / rows;
            mismatches += (h.ref_out.download()[0] != h.got_out.download()[0]);
        }
        SEPPIA_TEST_EQ(mismatches, 0);

        for (int m : {1, 2, 3, 4, 5, 7, 8}) {
            const int groups = n_vecs / m;
            int g_mism = 0;
            for (int g = 0; g < groups; ++g) {
                DeviceArray<uint16_t> x_dev(std::span<const uint16_t>(&h_all_bf16[sz(g * m, k_hidden)], sz(m, k_hidden)));
                run_ref(x_dev, m);
                run_pr(x_dev, m, h.stats_dev.get());
                ctx.sync();
                const auto rv = h.ref_out.download();
                const auto gv = h.got_out.download();
                for (int i = 0; i < m; ++i) g_mism += (rv[sz(i)] != gv[sz(i)]);
            }
            SEPPIA_TEST_EQ(g_mism, 0);

            std::vector<float> base_s, pruned_s;
            for (int g = 0; g < std::min(groups, 24); ++g) {
                DeviceArray<uint16_t> x_dev(std::span<const uint16_t>(&h_all_bf16[sz(g * m, k_hidden)], sz(m, k_hidden)));
                for (int w_it = 0; w_it < 2; ++w_it) { run_ref(x_dev, m); run_pr(x_dev, m); }
                ctx.sync();
                for (int it = 0; it < 5; ++it) {
                    base_s.push_back(event_elapsed_us(ev0, ev1, ctx.stream.get(), [&] { run_ref(x_dev, m); }));
                    pruned_s.push_back(event_elapsed_us(ev0, ev1, ctx.stream.get(), [&] { run_pr(x_dev, m); }));
                }
            }
            const float b_us = median_f32(base_s), p_us = median_f32(pruned_s);
            const auto fn = weights::name_of(fmt);
            std::printf("  fmt=%-4.*s M=%d | mismatch=0/%d | base=%6.1f us | pruned=%6.1f us | speedup=%.2fx\n",
                        static_cast<int>(fn.size()), fn.data(), m, groups * m, b_us, p_us, b_us / p_us);
        }

        if (fmt == weights::DenseFormat::int8) {
            DeviceArray<uint16_t> x4(std::span<const uint16_t>(h_all_bf16.data(), sz(4, k_hidden)));
            capture_and_run_once(ctx.stream.get(), [&] { run_pr(x4, 4); });
            run_ref(x4, 4);
            ctx.sync();
            SEPPIA_TEST_CHECK(h.got_out.download() == h.ref_out.download());

            constexpr int k_df_m = 7, k_df_k = 16;
            if (n_vecs >= k_df_m) {
                DeviceArray<uint16_t> x7(std::span<const uint16_t>(h_all_bf16.data(), sz(k_df_m, k_hidden)));
                DeviceArray<int32_t> tk_ids_dev(sz(k_df_m, k_df_k));
                DeviceArray<float> tk_vals_dev(sz(k_df_m, k_df_k));
                cuda::Graph gk;
                gk.capture(ctx.stream.get(), [&] {
                    head::pruned::topk(x7.get(), k_df_m, k_df_k, wb.desc, idx, tk_ids_dev.get(),
                                       tk_vals_dev.get(), h.ws(), ctx.stream.get(), h.stats_dev.get());
                });
                gk.instantiate(ctx.stream.get());
                gk.launch(ctx.stream.get());
                dense::gemv(x7.get(), k_df_m, k_hidden, wb.desc, h.ref_logits.get(), ctx.facts, ctx.paths, ctx.stream.get());
                ctx.sync();
                verify_topk_rows(k_df_m, rows, k_df_k, h.ref_logits.download(), tk_ids_dev.download(), tk_vals_dev.download());
                const auto tk_st = h.stats_dev.download()[0];
                const int nb = dense::gemv_topk_blocks(rows);
                DeviceArray<float> st_vals(sz(k_df_m, nb, k_df_k));
                DeviceArray<int32_t> st_ids(sz(k_df_m, nb, k_df_k));
                auto run_tb = [&] {
                    dense::gemv_topk(x7.get(), k_df_m, k_hidden, wb.desc, rows, k_df_k, st_vals.get(),
                                     st_ids.get(), ctx.facts, ctx.paths, ctx.stream.get());
                };
                for (int w_it = 0; w_it < 2; ++w_it) { run_tb(); gk.launch(ctx.stream.get()); }
                ctx.sync();
                std::vector<float> tk_base, tk_pruned;
                for (int it = 0; it < 5; ++it) {
                    tk_base.push_back(event_elapsed_us(ev0, ev1, ctx.stream.get(), run_tb));
                    tk_pruned.push_back(event_elapsed_us(ev0, ev1, ctx.stream.get(), [&] { gk.launch(ctx.stream.get()); }));
                }
                const float tb = median_f32(tk_base), tp = median_f32(tk_pruned);
                std::printf("  topk int8 M=%d k=%d | mismatch=0/%d | gemv_topk=%6.1f us | pruned_topk=%6.1f us | speedup=%.2fx | surv4=%.2f%%\n",
                            k_df_m, k_df_k, k_df_m * k_df_k, tb, tp, tb / tp,
                            100.0 * static_cast<double>(tk_st.surv4_rows) / rows);
            }
        }
        const auto fn = weights::name_of(fmt);
        std::printf("PASS real fmt=%.*s (build=%.1f ms): 0/%d mismatches | surv2=%.2f%% surv3=%.2f%% surv4=%.2f%% (pruned=%.2f%%)\n",
                    static_cast<int>(fn.size()), fn.data(), build_ms, n_vecs,
                    100.0 * sum_s2 / n_vecs, 100.0 * sum_s3 / n_vecs, 100.0 * sum_s4 / n_vecs,
                    100.0 * (1.0 - sum_s4 / n_vecs));
    }
}

void run_all_formats_bench(const GpuContext& ctx) {
    using F = weights::DenseFormat;
    Rng rng(20261215);
    constexpr int rows = 248320, cols = 2048;
    PrunedHarness h(rows, cols);
    const auto idx = h.idx(ctx.facts.sms, head::pruned::default_mma_mode(ctx.facts.cc_major));
    cuda::Event ev0 = cuda::Event::create(0);
    cuda::Event ev1 = cuda::Event::create(0);

    std::printf("\n=== Pruned Unembed Microbenchmark (rows=%d, cols=%d, sm_%d%d) ===\n", rows, cols,
                ctx.facts.cc_major, ctx.facts.cc_minor);
    std::printf("%-16s | %10s | %10s | %7s | %10s | %10s | %7s | %7s\n", "Format", "GEMV M=1",
                "Pruned M=1", "Speedup", "GEMV M=8", "Pruned M=8", "Speedup", "Surv4%");

    auto bench_one = [&](const char* label, const weights::Dense& w,
                         const std::vector<float>& ref_w) {
        head::pruned::build(w, idx, ctx.stream.get());
        ctx.sync();
        DeviceArray<uint16_t> x_dev(
            to_bf16(make_boosted_queries(rng, 8, rows, cols, ref_w, 0.4, 14.0f, false, false)));

        auto measure = [&](int m, float& base_us, float& pruned_us, double& surv4_pct) {
            cuda::Graph g_pr, g_base;
            g_pr.capture(ctx.stream.get(), [&] {
                head::pruned::argmax(x_dev.get(), m, w, idx, h.got_out.get(), h.ws(),
                                     ctx.stream.get(), h.stats_dev.get(), 0.0f);
            });
            g_pr.instantiate(ctx.stream.get());
            const bool has_gemv = dense::supports_gemv(w, m);
            if (has_gemv) {
                g_base.capture(ctx.stream.get(), [&] {
                    dense::gemv(x_dev.get(), m, cols, w, h.ref_logits.get(), ctx.facts, ctx.paths,
                                ctx.stream.get());
                    head::argmax(h.ref_logits.get(), m, rows, rows, h.ref_out.get(), h.hws(),
                                 ctx.stream.get());
                });
                g_base.instantiate(ctx.stream.get());
            }
            for (int i = 0; i < 3; ++i) {
                if (has_gemv) g_base.launch(ctx.stream.get());
                g_pr.launch(ctx.stream.get());
            }
            ctx.sync();
            if (has_gemv) {
                const auto rv = h.ref_out.download(), gv = h.got_out.download();
                for (int i = 0; i < m; ++i) SEPPIA_TEST_EQ(gv[sz(i)], rv[sz(i)]);
            }
            surv4_pct = 100.0 * static_cast<double>(h.stats_dev.download()[0].surv4_rows) / rows;
            std::vector<float> b_ms, p_ms;
            for (int i = 0; i < 15; ++i) {
                if (has_gemv) {
                    b_ms.push_back(event_elapsed_us(ev0, ev1, ctx.stream.get(),
                                                    [&] { g_base.launch(ctx.stream.get()); }));
                }
                p_ms.push_back(event_elapsed_us(ev0, ev1, ctx.stream.get(),
                                                [&] { g_pr.launch(ctx.stream.get()); }));
            }
            base_us = has_gemv ? median_f32(b_ms) : 0.0f;
            pruned_us = median_f32(p_ms);
        };

        float b1 = 0, p1 = 0, b8 = 0, p8 = 0;
        double s1 = 0, s8 = 0;
        measure(1, b1, p1, s1);
        measure(8, b8, p8, s8);
        std::printf("%-16s | %7.1f us | %7.1f us | %6.2fx | %7.1f us | %7.1f us | %6.2fx | %6.3f%%\n",
                    label, b1, p1, b1 > 0.0f ? b1 / p1 : 0.0f, b8, p8, b8 > 0.0f ? b8 / p8 : 0.0f,
                    s1);
    };

    {
        const std::vector<float> w_f32 = randn(rng, sz(rows, cols), 0.02);
        DeviceArray<uint16_t> w_bf16(to_bf16(w_f32));
        for (F fmt : {F::bf16, F::fp8, F::int8}) {
            WeightBundle wb = make_native_weights(w_bf16, rows, cols, fmt, ctx.stream.get());
            char lbl[16];
            const auto nm = weights::name_of(fmt);
            std::snprintf(lbl, sizeof(lbl), "%.*s", static_cast<int>(nm.size()), nm.data());
            bench_one(lbl, wb.desc, w_f32);
        }
    }
    for (F fmt : {F::int4, F::q8_0, F::q6_k, F::q5_k, F::q4_k, F::iq4_xs, F::q4_0, F::q5_0,
                  F::iq4_nl, F::mxfp4}) {
        const DenseMat dm = make_dense(rng, rows, cols, fmt, 0.03, true, 13, 77, GgufProfile::pruned);
        const std::vector<float> ref_w = dm.ref_f32();
        const auto nm = weights::name_of(fmt);
        char lbl[32];
        std::snprintf(lbl, sizeof(lbl), "%.*s", static_cast<int>(nm.size()), nm.data());
        bench_one(lbl, dm.desc(), ref_w);
        if (fmt == F::q8_0) {
            const SplitQ8Weight sp = split_q8_weight(ctx, dm.desc());
            bench_one("q8_0 (split)", sp.desc, ref_w);
        }
        if (fmt == F::q6_k || fmt == F::q8_0 || fmt == F::q4_k) {
            const S8tcWeight w_s8 = repack_s8tc_weight(ctx, dm.desc());
            std::snprintf(lbl, sizeof(lbl), "%.*s (s8tc)", static_cast<int>(nm.size()), nm.data());
            bench_one(lbl, w_s8.desc, ref_w);
        }
    }
}

void run_multi_width_suite(GpuContext& ctx) {
    VramScope vram;
    Rng rng(0x51208192ULL);
    const int rows = 512;
    for (int cols : {512, 1280, 2048, 2304, 5120, 8192}) {
        SEPPIA_TEST_CHECK(head::pruned::is_supported_cols(cols));
        std::vector<float> w_f32 = randn(rng, sz(rows, cols), 0.04);
        DeviceArray<uint16_t> w_bf16(to_bf16(w_f32));
        WeightBundle wb = make_native_weights(w_bf16, rows, cols, weights::DenseFormat::bf16,
                                              ctx.stream.get());
        PrunedHarness h(rows, cols, true);
        auto idx = h.idx();
        head::pruned::build(wb.desc, idx, ctx.stream.get());

        std::vector<float> x_f32(sz(1, cols), 0.0f);
        if (cols >= 5120) {
            for (int c = 4096; c < 5120; ++c) x_f32[sz(c)] = static_cast<float>(rng.normal());
        } else {
            x_f32 = randn(rng, sz(1, cols), 1.0);
        }
        DeviceArray<uint16_t> x_bf16(to_bf16(x_f32));
        head::pruned::argmax(x_bf16.get(), 1, wb.desc, idx, h.got_out.get(), h.ws(),
                             ctx.stream.get(), h.stats_dev.get());
        ctx.sync();

        int best_ref = 0;
        double best_dot = -1e300;
        for (int r = 0; r < rows; ++r) {
            double dot = 0.0;
            for (int c = 0; c < cols; ++c) {
                dot += static_cast<double>(bf16_to_f32(f32_to_bf16(w_f32[sz(r, cols) + c]))) *
                       static_cast<double>(bf16_to_f32(f32_to_bf16(x_f32[sz(c)])));
            }
            if (dot > best_dot) {
                best_dot = dot;
                best_ref = r;
            }
        }
        SEPPIA_TEST_EQ(h.got_out.download()[0], best_ref);
    }
    vram.check_clean("pruned_multi_width");
}

void run_wide_batch_suite(const GpuContext& ctx, bool fast) {
    using F = weights::DenseFormat;
    VramScope vram;
    {
    Rng rng(20261216);
    constexpr int rows = 1024, cols = 2048;
    PrunedHarness h(rows, cols, false, head::pruned::k_max_batch_rows);

    const std::vector<float> w_f32 = randn(rng, sz(rows, cols), 0.03);
    DeviceArray<uint16_t> w_bf16(to_bf16(w_f32));

    std::vector<uint8_t> nv_codes(sz(rows, cols / 2));
    std::vector<uint8_t> nv_scales(sz(rows, cols / 16));
    constexpr uint8_t k_e4m3_pos[8] = {0x30u, 0x34u, 0x38u, 0x3Au, 0x3Cu, 0x3Eu, 0x40u, 0x42u};
    for (uint8_t& c : nv_codes) c = static_cast<uint8_t>(rng.next());
    for (uint8_t& s : nv_scales) s = k_e4m3_pos[rng.next() & 7u];
    const float nv_gscale = 0.05f;
    std::vector<float> nv_ref(sz(rows, cols));
    for (int r = 0; r < rows; ++r) {
        model::dequant_nvfp4_native_row_f32(
            &nv_codes[sz(r, cols / 2)], &nv_scales[sz(r, cols / 16)], cols,
            &nv_ref[sz(r, cols)], nv_gscale);
    }
    DeviceArray<uint8_t> d_nv_codes(nv_codes), d_nv_scales(nv_scales);
    weights::Dense nv_desc{};
    nv_desc.data = d_nv_codes.get();
    nv_desc.scales = d_nv_scales.get();
    nv_desc.rows = rows;
    nv_desc.cols = cols;
    nv_desc.format = F::nvfp4;
    nv_desc.global_scale = nv_gscale;
    SEPPIA_TEST_CHECK(head::pruned::supports_weights(nv_desc));

    auto run_desc = [&](const char* label, const weights::Dense& desc,
                        const std::vector<float>& ref_w, bool use_gemv_ref) {
        for (head::pruned::MmaMode mode :
             {head::pruned::MmaMode::s8, head::pruned::MmaMode::b1_xor}) {
            if (mode == head::pruned::MmaMode::b1_xor && ctx.facts.cc_major >= 10) continue;
            const auto idx = h.idx(ctx.facts.sms, mode);
            head::pruned::build(desc, idx, ctx.stream.get());
            ctx.sync();
            for (int m : (fast ? std::vector<int>{16} : std::vector<int>{16, 24, 32})) {
                const auto x_f =
                    make_boosted_queries(rng, m, rows, cols, ref_w, 0.5, 12.0f, m == 16, true, true);
                const auto x_bf16 = to_bf16(x_f);
                DeviceArray<uint16_t> x_dev(x_bf16);
                std::vector<float> ref_logits(sz(m, rows));
                if (use_gemv_ref) {
                    DeviceArray<float> d_ref(sz(m, rows));
                    for (int off = 0; off < m; off += 8) {
                        const int cur = std::min(8, m - off);
                        dense::gemv(x_dev.get() + sz(off, cols), cur, cols, desc,
                                    d_ref.get() + sz(off, rows), ctx.facts, ctx.paths,
                                    ctx.stream.get());
                    }
                    ctx.sync();
                    ref_logits = d_ref.download();
                } else {
                    for (int mi = 0; mi < m; ++mi) {
                        for (int r = 0; r < rows; ++r) {
                            double acc = 0.0;
                            for (int c = 0; c < cols; ++c) {
                                acc += static_cast<double>(ref_w[sz(r, cols) + sz(c)]) *
                                       static_cast<double>(bf16_to_f32(x_bf16[sz(mi, cols) + sz(c)]));
                            }
                            ref_logits[sz(mi, rows) + sz(r)] = static_cast<float>(acc);
                        }
                    }
                }
                std::vector<int32_t> ref_argmax(sz(m));
                for (int mi = 0; mi < m; ++mi) {
                    float best_v = -1e30f;
                    int32_t best_r = 0;
                    for (int r = 0; r < rows; ++r) {
                        const float v = ref_logits[sz(mi, rows) + sz(r)];
                        if (v > best_v || (v == best_v && r < best_r)) {
                            best_v = v;
                            best_r = r;
                        }
                    }
                    ref_argmax[sz(mi)] = best_r;
                }
                head::pruned::argmax(x_dev.get(), m, desc, idx, h.got_out.get(), h.ws(),
                                     ctx.stream.get(), h.stats_dev.get(), 0.0f);
                ctx.sync();
                const auto got_am = h.got_out.download();
                for (int mi = 0; mi < m; ++mi) SEPPIA_TEST_EQ(got_am[sz(mi)], ref_argmax[sz(mi)]);

                constexpr int k_tk = 32;
                head::pruned::topk(x_dev.get(), m, k_tk, desc, idx, h.got_topk_ids.get(),
                                   h.got_topk_vals.get(), h.ws(), ctx.stream.get(),
                                   h.stats_dev.get(), use_gemv_ref);
                ctx.sync();
                verify_topk_rows(m, rows, k_tk, ref_logits, h.got_topk_ids.download(),
                                 h.got_topk_vals.download(), use_gemv_ref ? -1.0f : 1e-4f);
            }
            {
                constexpr int m_shared = 32;
                std::vector<float> x_sh(sz(m_shared, cols), 0.0f);
                const std::vector<float> noise = randn(rng, sz(m_shared, cols), 0.15);
                for (int mi = 0; mi < m_shared; ++mi) {
                    const int r_hot = (mi < 20) ? 17 : ((mi < 26) ? 103 : (200 + mi));
                    for (int c = 0; c < cols; ++c) {
                        x_sh[sz(mi, cols) + sz(c)] =
                            noise[sz(mi, cols) + sz(c)] + 8.0f * ref_w[sz(r_hot, cols) + sz(c)];
                    }
                }
                const auto x_bf16 = to_bf16(x_sh);
                DeviceArray<uint16_t> x_dev(x_bf16);
                std::vector<int32_t> ref_argmax(sz(m_shared));
                for (int mi = 0; mi < m_shared; ++mi) {
                    float best_v = -1e30f;
                    int32_t best_r = 0;
                    for (int r = 0; r < rows; ++r) {
                        double acc = 0.0;
                        for (int c = 0; c < cols; ++c) {
                            acc += static_cast<double>(ref_w[sz(r, cols) + sz(c)]) *
                                   static_cast<double>(bf16_to_f32(x_bf16[sz(mi, cols) + sz(c)]));
                        }
                        const float v = static_cast<float>(acc);
                        if (v > best_v || (v == best_v && r < best_r)) {
                            best_v = v;
                            best_r = r;
                        }
                    }
                    ref_argmax[sz(mi)] = best_r;
                }
                head::pruned::argmax(x_dev.get(), m_shared, desc, idx, h.got_out.get(), h.ws(),
                                     ctx.stream.get(), h.stats_dev.get(), 0.0f);
                ctx.sync();
                const auto got_am = h.got_out.download();
                for (int mi = 0; mi < m_shared; ++mi) {
                    SEPPIA_TEST_EQ(got_am[sz(mi)], ref_argmax[sz(mi)]);
                }
            }
            std::printf("PASS wide pruned %s mode=%s (M=16,24,32 + shared-survivor argmax + top32)\n",
                        label, mode == head::pruned::MmaMode::s8 ? "s8" : "b1_xor");
        }
    };

    for (F fmt : {F::int8, F::fp8, F::bf16}) {
        WeightBundle wb = make_native_weights(w_bf16, rows, cols, fmt, ctx.stream.get());
        const char* lbl = fmt == F::int8 ? "int8" : (fmt == F::fp8 ? "fp8" : "bf16");
        run_desc(lbl, wb.desc, w_f32, true);
    }
    {
        const DenseMat dm_q6 =
            make_dense(rng, rows, cols, F::q6_k, 0.03, true, 19, 83, GgufProfile::pruned);
        const std::vector<float> q6_s8_ref =
            decode_s8tc_ref_f32(F::q6_k, dm_q6.raw_host, rows, cols);
        const S8tcWeight w_q6_s8 = repack_s8tc_weight(ctx, dm_q6.desc());
        run_desc("q6_k (s8tc)", w_q6_s8.desc, q6_s8_ref, false);
    }
    run_desc("nvfp4", nv_desc, nv_ref, false);
    }
    vram.check_clean("pruned_wide_batch");
}

void run_adversarial_nonfinite_suite(const GpuContext& ctx) {
    VramScope vram;
    {
        Rng rng(0x5E991A04ULL);
        constexpr int rows = 512;
        constexpr int cols = k_hidden;
        constexpr int m = 8;
        const std::vector<float> w_f32 = randn(rng, sz(rows, cols), 0.12);
        const DeviceArray<uint16_t> w_bf16(to_bf16(w_f32));

        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const float pinf = std::numeric_limits<float>::infinity();
        const float ninf = -std::numeric_limits<float>::infinity();
        std::vector<float> x_f32 = randn(rng, sz(m, cols), 0.25);
        for (int c = 0; c < cols; ++c) {
            x_f32[sz(0, cols) + sz(c)] += 4.0f * w_f32[sz(37, cols) + sz(c)];
            x_f32[sz(6, cols) + sz(c)] += 4.0f * w_f32[sz(411, cols) + sz(c)];
        }
        x_f32[sz(1, cols) + 5] = qnan;
        for (int c = 0; c < cols; ++c) x_f32[sz(2, cols) + sz(c)] = qnan;
        x_f32[sz(3, cols) + 17] = pinf;
        x_f32[sz(4, cols) + 33] = ninf;
        x_f32[sz(5, cols) + 0] = pinf;
        x_f32[sz(5, cols) + 1] = ninf;
        x_f32[sz(7, cols) + sz(cols - 1)] = qnan;

        const std::vector<uint16_t> x_bf16 = to_bf16(x_f32);
        const DeviceArray<uint16_t> x_dev(x_bf16);

        for (weights::DenseFormat fmt :
             {weights::DenseFormat::fp8, weights::DenseFormat::int8, weights::DenseFormat::bf16}) {
            WeightBundle wb = make_native_weights(w_bf16, rows, cols, fmt, ctx.stream.get());
            DeviceArray<uint16_t> w_dq_dev(sz(rows, cols));
            dense::dequant_rows(wb.desc, w_dq_dev.get(), ctx.stream.get(), rows);
            ctx.sync();
            const std::vector<uint16_t> w_dq_h = w_dq_dev.download();
            std::vector<int32_t> expected(m, -1);
            for (int mi : {0, 6}) {
                float best_v = -std::numeric_limits<float>::infinity();
                int32_t best_r = 0;
                for (int r = 0; r < rows; ++r) {
                    double acc = 0.0;
                    for (int c = 0; c < cols; ++c) {
                        acc += static_cast<double>(bf16_to_f32(w_dq_h[sz(r, cols) + sz(c)])) *
                               static_cast<double>(bf16_to_f32(x_bf16[sz(mi, cols) + sz(c)]));
                    }
                    const float v = static_cast<float>(acc);
                    if (v > best_v || (v == best_v && r < best_r)) {
                        best_v = v;
                        best_r = r;
                    }
                }
                expected[static_cast<std::size_t>(mi)] = best_r;
            }

            PrunedHarness h(rows, cols, false, m);
            for (auto mode : {head::pruned::MmaMode::b1_xor, head::pruned::MmaMode::s8}) {
                if (mode == head::pruned::MmaMode::b1_xor && ctx.facts.cc_major >= 10) continue;
                auto idx = h.idx(0, mode);
                head::pruned::build(wb.desc, idx, ctx.stream.get());
                head::pruned::argmax(x_dev.get(), m, wb.desc, idx, h.got_out.get(), h.ws(),
                                     ctx.stream.get(), h.stats_dev.get(), 0.0f);
                weights::Dense gather = wb.desc;
                gather.rows = m;
                gather.row_map = h.got_out.get();
                DeviceArray<uint16_t> embed_out(sz(m, cols));
                CUDA_CHECK(cudaMemsetAsync(embed_out.get(), 0x5A, embed_out.bytes(),
                                           ctx.stream.get()));
                dense::dequant_rows(gather, embed_out.get(), ctx.stream.get(), rows);
                ctx.sync();

                const auto got = h.got_out.download();
                const auto emb = embed_out.download();
                for (int mi = 0; mi < m; ++mi) {
                    const int32_t exp_tok = expected[static_cast<std::size_t>(mi)];
                    SEPPIA_TEST_EQ(got[static_cast<std::size_t>(mi)], exp_tok);
                    for (int c = 0; c < cols; ++c) {
                        const uint16_t got_u = emb[sz(mi, cols) + sz(c)];
                        const uint16_t exp_u =
                            exp_tok >= 0 ? w_dq_h[sz(exp_tok, cols) + sz(c)]
                                         : static_cast<uint16_t>(0u);
                        SEPPIA_TEST_EQ(got_u, exp_u);
                    }
                }

                constexpr int top_k = 8;
                head::pruned::topk(x_dev.get(), m, top_k, wb.desc, idx, h.got_topk_ids.get(),
                                   h.got_topk_vals.get(), h.ws(), ctx.stream.get(),
                                   h.stats_dev.get(), true);
                ctx.sync();
                const auto tk_ids = h.got_topk_ids.download();
                for (int mi = 0; mi < m; ++mi) {
                    const int32_t exp_tok = expected[static_cast<std::size_t>(mi)];
                    for (int k = 0; k < top_k; ++k) {
                        const int32_t tid = tk_ids[sz(mi, top_k) + sz(k)];
                        SEPPIA_TEST_CHECK(tid != 0x7FFFFFFF);
                        if (exp_tok < 0) {
                            SEPPIA_TEST_EQ(tid, -1);
                        } else if (k == 0) {
                            SEPPIA_TEST_EQ(tid, exp_tok);
                        } else {
                            SEPPIA_TEST_CHECK(tid >= 0 && tid < rows);
                        }
                    }
                }
            }
        }
        std::printf("PASS adversarial non-finite pruned_unembed (argmax+topk) -> dequant_rows\n");
    }
    vram.check_clean("pruned_adversarial_nonfinite");
}

void run_wide_non_mult4_and_graph_stress_suite(const GpuContext& ctx, bool fast) {
    VramScope vram;
    {
        Rng rng(0x5E991A32ULL);
        constexpr int rows = 2048;
        constexpr int cols = 2048;
        constexpr int max_m = 32;
        const std::vector<float> w_f32 = randn(rng, sz(rows, cols), 0.12);
        const DeviceArray<uint16_t> w_bf16(to_bf16(w_f32));
        WeightBundle wb =
            make_native_weights(w_bf16, rows, cols, weights::DenseFormat::int8, ctx.stream.get());

        DeviceArray<uint16_t> w_dq_dev(sz(rows, cols));
        dense::dequant_rows(wb.desc, w_dq_dev.get(), ctx.stream.get(), rows);
        ctx.sync();
        const std::vector<uint16_t> w_dq_h = w_dq_dev.download();

        std::vector<float> x_f32 = randn(rng, sz(max_m, cols), 0.25);
        for (int mi = 0; mi < max_m; ++mi) {
            const int target_row = (mi * 59 + 13) % rows;
            for (int c = 0; c < cols; ++c) {
                x_f32[sz(mi, cols) + sz(c)] += 2.5f * w_f32[sz(target_row, cols) + sz(c)];
            }
        }
        const std::vector<uint16_t> x_bf16 = to_bf16(x_f32);
        const DeviceArray<uint16_t> x_dev(x_bf16);

        std::vector<int32_t> expected(max_m, 0);
        for (int mi = 0; mi < max_m; ++mi) {
            float best_v = -std::numeric_limits<float>::infinity();
            int32_t best_r = 0;
            for (int r = 0; r < rows; ++r) {
                double acc = 0.0;
                for (int c = 0; c < cols; ++c) {
                    acc += static_cast<double>(bf16_to_f32(w_dq_h[sz(r, cols) + sz(c)])) *
                           static_cast<double>(bf16_to_f32(x_bf16[sz(mi, cols) + sz(c)]));
                }
                const float v = static_cast<float>(acc);
                if (v > best_v || (v == best_v && r < best_r)) {
                    best_v = v;
                    best_r = r;
                }
            }
            expected[static_cast<std::size_t>(mi)] = best_r;
        }

        PrunedHarness h(rows, cols, false, max_m);
        auto idx = h.idx(0, head::pruned::MmaMode::s8);
        head::pruned::build(wb.desc, idx, ctx.stream.get());

        for (int m_count : (fast ? std::vector<int>{9, 30} : std::vector<int>{9, 10, 11, 18, 30})) {
            head::pruned::argmax(x_dev.get(), m_count, wb.desc, idx, h.got_out.get(), h.ws(),
                                 ctx.stream.get(), h.stats_dev.get(), 0.0f);
            ctx.sync();
            const auto got = h.got_out.download();
            for (int mi = 0; mi < m_count; ++mi) {
                SEPPIA_TEST_EQ(got[static_cast<std::size_t>(mi)],
                               expected[static_cast<std::size_t>(mi)]);
            }
        }

        cuda::Graph graph;
        graph.capture(ctx.stream.get(), [&] {
            head::pruned::argmax(x_dev.get(), max_m, wb.desc, idx, h.got_out.get(), h.ws(),
                                 ctx.stream.get(), h.stats_dev.get(), 0.0f);
        });
        graph.instantiate(ctx.stream.get());
        const int stress_iters = fast ? 3 : 100;
        for (int iter = 0; iter < stress_iters; ++iter) {
            graph.launch(ctx.stream.get());
            ctx.sync();
            const auto got = h.got_out.download();
            for (int mi = 0; mi < max_m; ++mi) {
                SEPPIA_TEST_EQ(got[static_cast<std::size_t>(mi)],
                               expected[static_cast<std::size_t>(mi)]);
            }
        }
        std::printf("PASS pruned_unembed wide s8 non-mult4 (9,10,11,18,30) + 100x m=32 graph stress\n");
    }
    vram.check_clean("pruned_wide_non_mult4_graph_stress");
}

}  // namespace

int main(int argc, char** argv) {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    bool bench_only = false;
    bool fast = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--bench") bench_only = true;
        if (arg == "--fast") fast = true;
    }
    return seppia::test::run("kernels_pruned_unembed", [bench_only, fast] {
        GpuContext ctx;
        if (bench_only) {
            run_all_formats_bench(ctx);
            return;
        }
        run_synthetic_suite(ctx, fast);
        run_synthetic_q6k_2048_suite(ctx, fast);
        run_synthetic_all_formats_suite(ctx, fast);
        run_multi_width_suite(ctx);
        run_wide_batch_suite(ctx, fast);
        run_wide_non_mult4_and_graph_stress_suite(ctx, fast);
        run_adversarial_nonfinite_suite(ctx);
        if (!fast) run_real_inkling_suite(ctx);
    });
}
