#include "kernels/attn/gqa_qsa.h"
#include "l0_common.h"
#include "seppia/kv.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <cstring>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;
namespace attn = seppia::kernels::attn;

constexpr int k_hq = 16;
constexpr int k_hkv = 2;
constexpr int k_d = attn::k_gqa_head_dim;
constexpr int k_qsa_hq = 4;
constexpr int k_qsa_d = attn::k_qsa_head_dim;
constexpr int k_qsa_r = attn::k_qsa_compress_ratio;

std::vector<double> cpu_gqa_ref(const std::vector<float>& q, const std::vector<float>& k,
                                const std::vector<float>& v, const std::vector<float>* gate,
                                int gate_head_stride, int gate_row_stride, int tokens, int pos0,
                                int q_heads, int kv_heads, int head_dim,
                                const std::vector<std::vector<int>>* sparse_keys) {
    const int gqa = q_heads / kv_heads;
    const double scale = 1.0 / std::sqrt(static_cast<double>(head_dim));
    std::vector<double> out(static_cast<std::size_t>(tokens) * q_heads * head_dim, 0.0);

    for (int ti = 0; ti < tokens; ++ti) {
        const int ctx = pos0 + ti + 1;
        std::vector<int> key_list;
        if (sparse_keys != nullptr) {
            key_list = (*sparse_keys)[static_cast<std::size_t>(ti)];
        } else {
            key_list.resize(static_cast<std::size_t>(ctx));
            std::iota(key_list.begin(), key_list.end(), 0);
        }

        for (int hq = 0; hq < q_heads; ++hq) {
            const int g = hq / gqa;
            const std::size_t q_off = (static_cast<std::size_t>(ti) * q_heads + hq) * head_dim;

            double mx = -1e300;
            std::vector<double> logits(key_list.size(), 0.0);
            for (std::size_t j = 0; j < key_list.size(); ++j) {
                const int kt = key_list[j];
                const std::size_t k_off = (static_cast<std::size_t>(kt) * kv_heads + g) * head_dim;
                double dot = 0.0;
                for (int d = 0; d < head_dim; ++d) {
                    dot += static_cast<double>(q[q_off + d]) * static_cast<double>(k[k_off + d]);
                }
                logits[j] = dot * scale;
                if (logits[j] > mx) mx = logits[j];
            }

            double l = 0.0;
            std::vector<double> probs(key_list.size(), 0.0);
            for (std::size_t j = 0; j < key_list.size(); ++j) {
                probs[j] = std::exp(logits[j] - mx);
                l += probs[j];
            }

            const double inv_l = l > 0.0 ? (1.0 / l) : 0.0;
            for (int d = 0; d < head_dim; ++d) {
                double acc = 0.0;
                for (std::size_t j = 0; j < key_list.size(); ++j) {
                    const int kt = key_list[j];
                    const std::size_t v_off =
                        (static_cast<std::size_t>(kt) * kv_heads + g) * head_dim;
                    acc += probs[j] * static_cast<double>(v[v_off + d]);
                }
                double val = acc * inv_l;
                if (gate != nullptr) {
                    const std::size_t g_off = static_cast<std::size_t>(ti) * gate_row_stride +
                                              static_cast<std::size_t>(hq) * gate_head_stride + d;
                    val *= sigmoid_f64(static_cast<double>((*gate)[g_off]));
                }
                out[q_off + d] = val;
            }
        }
    }
    return out;
}

struct SealBuffers {
    DeviceArray<uint8_t> k_cache;
    DeviceArray<uint8_t> v_cache;
    DeviceArray<uint8_t> aux_cache;
    DeviceArray<uint16_t> k_sink;
    DeviceArray<uint16_t> v_sink;
    DeviceArray<uint16_t> k_win;
    DeviceArray<uint16_t> v_win;

    SealBuffers(kv::Format fmt, int max_tokens, int kv_heads, int head_dim) {
        const std::size_t n_blocks = kv::blocks(fmt, max_tokens);
        k_cache = DeviceArray<uint8_t>(n_blocks * kv_heads *
                                       attn::gqa_seal_k_block_bytes(fmt, head_dim));
        v_cache = DeviceArray<uint8_t>(n_blocks * kv_heads *
                                       attn::gqa_seal_v_block_bytes(fmt, head_dim));
        aux_cache = DeviceArray<uint8_t>(n_blocks * kv_heads *
                                         attn::gqa_seal_aux_block_bytes(head_dim));
        k_sink = DeviceArray<uint16_t>(attn::gqa_seal_sink_bytes(kv_heads, head_dim) / 2);
        v_sink = DeviceArray<uint16_t>(attn::gqa_seal_sink_bytes(kv_heads, head_dim) / 2);
        k_win = DeviceArray<uint16_t>(attn::gqa_seal_win_bytes(kv_heads, head_dim) / 2);
        v_win = DeviceArray<uint16_t>(attn::gqa_seal_win_bytes(kv_heads, head_dim) / 2);
    }
};

struct PackedKv {
    DeviceArray<uint16_t> k_bf16;
    DeviceArray<uint16_t> v_bf16;
    DeviceArray<uint8_t> k_fp8;
    DeviceArray<uint8_t> v_fp8;
    std::unique_ptr<SealBuffers> seal;
    void* k_cache = nullptr;
    void* v_cache = nullptr;
    void* aux_cache = nullptr;
    void* k_sink = nullptr;
    void* v_sink = nullptr;
    void* k_win = nullptr;
    void* v_win = nullptr;

    PackedKv(kv::Format fmt, int max_tokens, int kv_heads, int head_dim) {
        const std::size_t elems = static_cast<std::size_t>(max_tokens) * kv_heads * head_dim;
        if (fmt == kv::Format::bf16) {
            k_bf16 = DeviceArray<uint16_t>(elems);
            v_bf16 = DeviceArray<uint16_t>(elems);
            k_cache = k_bf16.get();
            v_cache = v_bf16.get();
        } else if (fmt == kv::Format::fp8) {
            k_fp8 = DeviceArray<uint8_t>(elems);
            v_fp8 = DeviceArray<uint8_t>(elems);
            k_cache = k_fp8.get();
            v_cache = v_fp8.get();
        } else {
            seal = std::make_unique<SealBuffers>(fmt, max_tokens, kv_heads, head_dim);
            k_cache = seal->k_cache.get();
            v_cache = seal->v_cache.get();
            aux_cache = seal->aux_cache.get();
            k_sink = seal->k_sink.get();
            v_sink = seal->v_sink.get();
            k_win = seal->k_win.get();
            v_win = seal->v_win.get();
        }
    }

    template <class T>
    void bind(T& args) const noexcept {
        args.k_cache = k_cache;
        args.v_cache = v_cache;
        args.aux_cache = aux_cache;
        args.k_sink = k_sink;
        args.v_sink = v_sink;
        args.k_win = k_win;
        args.v_win = v_win;
    }

    void pack_all(const GpuContext& gpu, kv::Format fmt, const uint16_t* k, const uint16_t* v,
                  int tokens, const attn::GqaShape& shape) const {
        attn::GqaPackKv pack{};
        pack.format = fmt;
        pack.k = k;
        pack.v = v;
        pack.tokens = tokens;
        pack.pos0 = 0;
        pack.shape = shape;
        bind(pack);
        attn::gqa_pack_kv(pack, gpu.stream.get());
    }
};

void quantize_fp8_ref(kv::Format fmt, std::vector<float>& k_ref, std::vector<float>& v_ref) {
    if (fmt != kv::Format::fp8) return;
    for (float& x : k_ref) x = fp8_e4m3_to_f32(f32_to_e4m3(x));
    for (float& x : v_ref) x = fp8_e4m3_to_f32(f32_to_e4m3(x));
}

void check_gqa_accuracy(kv::Format fmt, double rel, double cos) {
    if (fmt == kv::Format::bf16 || fmt == kv::Format::fp8) {
        SEPPIA_TEST_CHECK(rel < 1e-2);
        SEPPIA_TEST_CHECK(cos > 0.9999);
    } else if (fmt == kv::Format::seal3) {
        SEPPIA_TEST_CHECK(rel < 0.12);
        SEPPIA_TEST_CHECK(cos > 0.99);
    } else {
        SEPPIA_TEST_CHECK(rel < 0.25);
        SEPPIA_TEST_CHECK(cos > 0.96);
    }
}

void verify_qsa_topk_row(const std::vector<float>& q_idx,
                         const std::vector<std::array<double, k_qsa_d>>& pool_f64, int mi,
                         int n_vis_blocks, const int32_t* got_row, int k_expect,
                         bool check_exact_bounds) {
    const double inv_sqrt_qsa = 1.0 / std::sqrt(static_cast<double>(k_qsa_d));
    std::vector<std::pair<double, int>> scored;
    scored.reserve(static_cast<std::size_t>(n_vis_blocks));
    for (int b = 0; b < n_vis_blocks; ++b) {
        double total = 0.0;
        for (int h = 0; h < k_qsa_hq; ++h) {
            const std::size_t q_off = (static_cast<std::size_t>(mi) * k_qsa_hq + h) * k_qsa_d;
            double dot = 0.0;
            for (int d = 0; d < k_qsa_d; ++d) {
                dot += static_cast<double>(q_idx[q_off + d]) *
                       pool_f64[static_cast<std::size_t>(b)][d];
            }
            if (dot > 0.0) total += dot;
        }
        scored.emplace_back(total * inv_sqrt_qsa, b);
    }
    std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });

    int exact_matches = 0;
    for (int i = 0; i < k_expect; ++i) {
        const int got_b = got_row[i];
        if (check_exact_bounds) SEPPIA_TEST_CHECK(got_b >= 0 && got_b < n_vis_blocks);
        if (got_b == scored[static_cast<std::size_t>(i)].second) ++exact_matches;
    }
    SEPPIA_TEST_CHECK(exact_matches >= k_expect - 2);
}

void test_gqa_dense_format(const GpuContext& gpu, kv::Format fmt, int total_ctx, int m_decode,
                           bool with_gate, bool interleaved_gate, bool use_pos_dev, uint64_t seed) {
    Rng rng(seed);
    const attn::GqaShape shape{.q_heads = k_hq, .kv_heads = k_hkv, .head_dim = k_d};

    const auto k_all = randn_bf16(rng, static_cast<std::size_t>(total_ctx) * k_hkv * k_d, 0.5);
    const auto v_all = randn_bf16(rng, static_cast<std::size_t>(total_ctx) * k_hkv * k_d, 0.5);
    const auto q_prefill =
        randn_bf16(rng, static_cast<std::size_t>(total_ctx) * k_hq * k_d, 0.5);

    const int gate_hs = interleaved_gate ? (2 * k_d) : k_d;
    const int gate_rs = k_hq * gate_hs;
    std::vector<float> gate_buf;
    if (with_gate) {
        gate_buf = randn_bf16(rng, static_cast<std::size_t>(total_ctx) * gate_rs, 1.0);
    }

    DeviceArray<uint16_t> d_k_in(to_bf16(k_all));
    DeviceArray<uint16_t> d_v_in(to_bf16(v_all));
    DeviceArray<uint16_t> d_q_pre(to_bf16(q_prefill));
    DeviceArray<uint16_t> d_gate_pre(with_gate ? to_bf16(gate_buf) : std::vector<uint16_t>{});
    DeviceArray<uint16_t> d_out_pre(static_cast<std::size_t>(total_ctx) * k_hq * k_d);

    PackedKv kv_buf(fmt, total_ctx, k_hkv, k_d);
    if (kv::is_sealed(fmt) && use_pos_dev && total_ctx > 400) {
        const int pre_n = total_ctx - 24;
        kv_buf.pack_all(gpu, fmt, d_k_in.get(), d_v_in.get(), pre_n, shape);

        DeviceArray<int64_t> d_pos(1);
        for (int p = pre_n; p < total_ctx; p += m_decode) {
            const int step = std::min(m_decode, total_ctx - p);
            std::vector<int64_t> hp = {p};
            d_pos.upload(hp);
            attn::GqaPackKv dp{};
            dp.format = fmt;
            dp.k = d_k_in.get() + static_cast<std::size_t>(p) * k_hkv * k_d;
            dp.v = d_v_in.get() + static_cast<std::size_t>(p) * k_hkv * k_d;
            dp.tokens = step;
            dp.pos_dev = d_pos.get();
            dp.shape = shape;
            kv_buf.bind(dp);
            attn::gqa_pack_kv(dp, gpu.stream.get());

            attn::GqaSealStep st{};
            st.format = fmt;
            st.pos = d_pos.get();
            st.m = step;
            st.layers = 1;
            st.k_cache[0] = kv_buf.seal->k_cache.get();
            st.v_cache[0] = kv_buf.seal->v_cache.get();
            st.aux_cache[0] = kv_buf.seal->aux_cache.get();
            st.k_win[0] = kv_buf.seal->k_win.get();
            st.v_win[0] = kv_buf.seal->v_win.get();
            st.shape = shape;
            attn::gqa_seal_step(st, gpu.stream.get());
            gpu.sync();
        }
    } else {
        kv_buf.pack_all(gpu, fmt, d_k_in.get(), d_v_in.get(), total_ctx, shape);
    }

    const int prefill_tail = std::min(total_ctx, 32);
    const int prefill_pos0 = total_ctx - prefill_tail;
    attn::GqaPrefill pre{};
    pre.q = d_q_pre.get() + static_cast<std::size_t>(prefill_pos0) * k_hq * k_d;
    pre.gate = with_gate
                   ? (d_gate_pre.get() + static_cast<std::size_t>(prefill_pos0) * gate_rs +
                      (interleaved_gate ? k_d : 0))
                   : nullptr;
    pre.gate_head_stride = with_gate ? gate_hs : 0;
    pre.gate_row_stride = with_gate ? gate_rs : 0;
    pre.format = fmt;
    kv_buf.bind(pre);
    pre.tokens = prefill_tail;
    pre.pos0 = prefill_pos0;
    pre.kv_len = total_ctx;
    pre.out = d_out_pre.get();
    pre.shape = shape;
    attn::gqa_prefill(pre, gpu.stream.get());

    const int dec_pos0 = total_ctx - m_decode;
    DeviceArray<int64_t> d_dec_pos(std::vector<int64_t>{dec_pos0});
    const std::size_t scratch_b = attn::gqa_decode_scratch_bytes(m_decode, shape);
    DeviceArray<uint8_t> d_scratch(scratch_b);
    DeviceArray<uint16_t> d_out_dec(static_cast<std::size_t>(m_decode) * k_hq * k_d);

    attn::GqaDecode dec{};
    dec.q = d_q_pre.get() + static_cast<std::size_t>(dec_pos0) * k_hq * k_d;
    dec.gate = with_gate
                   ? (d_gate_pre.get() + static_cast<std::size_t>(dec_pos0) * gate_rs +
                      (interleaved_gate ? k_d : 0))
                   : nullptr;
    dec.gate_head_stride = with_gate ? gate_hs : 0;
    dec.gate_row_stride = with_gate ? gate_rs : 0;
    dec.m = m_decode;
    dec.format = fmt;
    kv_buf.bind(dec);
    dec.pos0 = use_pos_dev ? 0 : dec_pos0;
    dec.pos_dev = use_pos_dev ? d_dec_pos.get() : nullptr;
    dec.max_ctx_tokens = total_ctx;
    dec.scratch = d_scratch.get();
    dec.scratch_bytes = scratch_b;
    dec.out = d_out_dec.get();
    dec.shape = shape;
    attn::gqa_decode(dec, gpu.stream.get());
    gpu.sync();

    std::vector<float> k_ref = k_all;
    std::vector<float> v_ref = v_all;
    quantize_fp8_ref(fmt, k_ref, v_ref);

    std::vector<float> q_slice(
        q_prefill.begin() + static_cast<std::ptrdiff_t>(prefill_pos0) * k_hq * k_d,
        q_prefill.end());
    std::vector<float> gate_slice;
    if (with_gate) {
        gate_slice.assign(
            gate_buf.begin() + static_cast<std::ptrdiff_t>(prefill_pos0) * gate_rs +
                (interleaved_gate ? k_d : 0),
            gate_buf.end());
    }
    const auto ref_pre =
        cpu_gqa_ref(q_slice, k_ref, v_ref, with_gate ? &gate_slice : nullptr, gate_hs, gate_rs,
                    prefill_tail, prefill_pos0, k_hq, k_hkv, k_d, nullptr);

    auto got_pre = bf16_download(d_out_pre);
    got_pre.resize(ref_pre.size());
    const auto got_dec = bf16_download(d_out_dec);
    const std::size_t dec_off = static_cast<std::size_t>(prefill_tail - m_decode) * k_hq * k_d;
    const std::vector<double> ref_dec(ref_pre.begin() + static_cast<std::ptrdiff_t>(dec_off),
                                      ref_pre.end());

    const double pre_rel = rel_l2(got_pre, ref_pre);
    const double pre_cos = cosine(got_pre, ref_pre);
    const double dec_rel = rel_l2(got_dec, ref_dec);
    const double dec_cos = cosine(got_dec, ref_dec);
    check_gqa_accuracy(fmt, pre_rel, pre_cos);
    check_gqa_accuracy(fmt, dec_rel, dec_cos);

    std::printf("  gqa_%s ctx=%d m=%d gate=%d/%d pos_dev=%d: pre_rel=%.5f dec_rel=%.5f cos=%.6f\n",
                std::string(kv::name_of(fmt)).c_str(), total_ctx, m_decode, with_gate ? 1 : 0,
                interleaved_gate ? 2 : 1, use_pos_dev ? 1 : 0, pre_rel, dec_rel, dec_cos);
}

void test_qsa_indexer_and_sparse_decode(const GpuContext& gpu, kv::Format fmt, int m_decode,
                                        int ctx_len, int budget, uint64_t seed) {
    Rng rng(seed);
    const int top_blocks = budget / k_qsa_r;
    constexpr int k_rotary = 64;
    constexpr float k_theta = 10000000.0f;
    constexpr float k_eps = 1e-6f;

    const int max_blocks = (ctx_len + k_qsa_r - 1) / k_qsa_r;
    const auto k_idx_raw = randn_bf16(rng, static_cast<std::size_t>(ctx_len) * k_qsa_d, 0.7);
    const auto k_norm_w = randn(rng, k_qsa_d, 0.25, 1.0);
    const auto q_idx = randn_bf16(rng, static_cast<std::size_t>(m_decode) * k_qsa_hq * k_qsa_d, 0.7);

    DeviceArray<uint16_t> d_k_idx_raw(to_bf16(k_idx_raw));
    DeviceArray<float> d_k_norm_w(k_norm_w);
    DeviceArray<float> d_k_tail(static_cast<std::size_t>(k_qsa_r) * k_qsa_d);
    DeviceArray<uint8_t> d_k_pool(static_cast<std::size_t>(max_blocks) * k_qsa_d);

    const int c0 = std::min(317, std::max(1, ctx_len - 10));
    const std::array<int, 5> chunks = {c0, 1, 1, 7, ctx_len - c0 - 9};
    int cur_pos = 0;
    for (int c : chunks) {
        attn::QsaIndexAppend app{};
        app.k_raw = d_k_idx_raw.get() + static_cast<std::size_t>(cur_pos) * k_qsa_d;
        app.k_norm_weight = d_k_norm_w.get();
        app.norm_eps = k_eps;
        app.rotary_dim = k_rotary;
        app.rope_theta = k_theta;
        app.head_dim = k_qsa_d;
        app.compress_ratio = k_qsa_r;
        app.tokens = c;
        app.pos0 = cur_pos;
        app.k_raw_tail = d_k_tail.get();
        app.k_pool_fp8 = d_k_pool.get();
        attn::qsa_index_append(app, gpu.stream.get());
        cur_pos += c;
    }
    SEPPIA_TEST_EQ(cur_pos, ctx_len);

    const int dec_pos0 = ctx_len - m_decode;
    DeviceArray<uint16_t> d_q_idx(to_bf16(q_idx));
    DeviceArray<int64_t> d_pos(std::vector<int64_t>{dec_pos0});
    const std::size_t sel_scratch_b = attn::qsa_index_select_scratch_bytes(m_decode, max_blocks);
    DeviceArray<uint8_t> d_sel_scratch(sel_scratch_b);
    DeviceArray<int32_t> d_sel_blocks(static_cast<std::size_t>(m_decode) * top_blocks);
    DeviceArray<int32_t> d_sel_counts(m_decode);

    attn::QsaIndexSelect sel{};
    sel.q_idx = d_q_idx.get();
    sel.k_pool_fp8 = d_k_pool.get();
    sel.m = m_decode;
    sel.q_heads = k_qsa_hq;
    sel.head_dim = k_qsa_d;
    sel.compress_ratio = k_qsa_r;
    sel.budget_tokens = budget;
    sel.pos_dev = d_pos.get();
    sel.max_blocks = max_blocks;
    sel.scratch = d_sel_scratch.get();
    sel.scratch_bytes = sel_scratch_b;
    sel.selected_blocks = d_sel_blocks.get();
    sel.selected_counts = d_sel_counts.get();
    attn::qsa_index_select(sel, gpu.stream.get());
    gpu.sync();

    const auto got_pool_fp8 = d_k_pool.download();
    const auto got_sel_blocks = d_sel_blocks.download();
    const auto got_sel_counts = d_sel_counts.download();

    const int full_blocks = ctx_len / k_qsa_r;
    std::vector<std::array<double, k_qsa_d>> ref_pool(static_cast<std::size_t>(full_blocks));
    double max_pool_diff = 0.0;
    for (int b = 0; b < full_blocks; ++b) {
        std::array<double, k_qsa_d> mu{};
        for (int i = 0; i < k_qsa_r; ++i) {
            const std::size_t off = static_cast<std::size_t>(b * k_qsa_r + i) * k_qsa_d;
            for (int d = 0; d < k_qsa_d; ++d) mu[d] += static_cast<double>(k_idx_raw[off + d]);
        }
        double ss = 0.0;
        for (int d = 0; d < k_qsa_d; ++d) {
            mu[d] /= static_cast<double>(k_qsa_r);
            ss += mu[d] * mu[d];
        }
        const double rs = 1.0 / std::sqrt(ss / static_cast<double>(k_qsa_d) + k_eps);
        for (int d = 0; d < k_qsa_d; ++d) mu[d] *= rs * static_cast<double>(k_norm_w[d]);

        const int half_rot = k_rotary / 2;
        const double block_pos = static_cast<double>(b * k_qsa_r);
        for (int pair = 0; pair < half_rot; ++pair) {
            const double inv_freq =
                std::pow(static_cast<double>(k_theta), -2.0 * pair / static_cast<double>(k_rotary));
            const double ang = block_pos * inv_freq;
            const double c = std::cos(ang);
            const double s = std::sin(ang);
            const double x0 = mu[pair];
            const double x1 = mu[pair + half_rot];
            mu[pair] = x0 * c - x1 * s;
            mu[pair + half_rot] = x0 * s + x1 * c;
        }

        for (int d = 0; d < k_qsa_d; ++d) {
            const double got_v =
                static_cast<double>(fp8_e4m3_to_f32(got_pool_fp8[static_cast<std::size_t>(b) * k_qsa_d + d]));
            const double exp_v = static_cast<double>(fp8_e4m3_to_f32(f32_to_e4m3(static_cast<float>(mu[d]))));
            max_pool_diff = std::max(max_pool_diff, std::abs(got_v - exp_v));
            ref_pool[static_cast<std::size_t>(b)][d] = got_v;
        }
    }
    SEPPIA_TEST_CHECK(max_pool_diff < 1e-2);

    std::vector<std::vector<int>> sparse_keys(m_decode);
    for (int mi = 0; mi < m_decode; ++mi) {
        const int ctx_mi = dec_pos0 + mi + 1;
        const int n_vis_blocks = ctx_mi / k_qsa_r;
        const int k_expect = std::min(n_vis_blocks, top_blocks);
        SEPPIA_TEST_EQ(got_sel_counts[mi], k_expect);
        const int32_t* const got_row =
            got_sel_blocks.data() + static_cast<std::size_t>(mi) * top_blocks;
        verify_qsa_topk_row(q_idx, ref_pool, mi, n_vis_blocks, got_row, k_expect, true);
        for (int i = 0; i < k_expect; ++i) {
            for (int r = 0; r < k_qsa_r; ++r) sparse_keys[mi].push_back(got_row[i] * k_qsa_r + r);
        }
        for (int i = k_expect; i < top_blocks; ++i) SEPPIA_TEST_EQ(got_row[i], -1);
        for (int t = n_vis_blocks * k_qsa_r; t < ctx_mi; ++t) sparse_keys[mi].push_back(t);
    }

    const attn::GqaShape shape{.q_heads = k_hq, .kv_heads = k_hkv, .head_dim = k_d};
    const auto k_all = randn_bf16(rng, static_cast<std::size_t>(ctx_len) * k_hkv * k_d, 0.5);
    const auto v_all = randn_bf16(rng, static_cast<std::size_t>(ctx_len) * k_hkv * k_d, 0.5);
    const auto q_dec = randn_bf16(rng, static_cast<std::size_t>(m_decode) * k_hq * k_d, 0.5);
    const auto gate_dec = randn_bf16(rng, static_cast<std::size_t>(m_decode) * k_hq * k_d, 1.0);

    DeviceArray<uint16_t> d_k_in(to_bf16(k_all));
    DeviceArray<uint16_t> d_v_in(to_bf16(v_all));
    DeviceArray<uint16_t> d_q_dec(to_bf16(q_dec));
    DeviceArray<uint16_t> d_gate_dec(to_bf16(gate_dec));
    DeviceArray<uint16_t> d_out_dec(static_cast<std::size_t>(m_decode) * k_hq * k_d);

    PackedKv kv_buf(fmt, ctx_len, k_hkv, k_d);
    kv_buf.pack_all(gpu, fmt, d_k_in.get(), d_v_in.get(), ctx_len, shape);

    const std::size_t scratch_b = attn::gqa_decode_scratch_bytes(m_decode, shape);
    DeviceArray<uint8_t> d_scratch(scratch_b);
    attn::GqaDecode dec{};
    dec.q = d_q_dec.get();
    dec.gate = d_gate_dec.get();
    dec.m = m_decode;
    dec.format = fmt;
    kv_buf.bind(dec);
    dec.pos_dev = d_pos.get();
    dec.max_ctx_tokens = ctx_len;
    dec.selected_blocks = d_sel_blocks.get();
    dec.top_blocks = top_blocks;
    dec.compress_ratio = k_qsa_r;
    dec.budget_tokens = budget;
    dec.scratch = d_scratch.get();
    dec.scratch_bytes = scratch_b;
    dec.out = d_out_dec.get();
    dec.shape = shape;
    attn::gqa_decode(dec, gpu.stream.get());
    gpu.sync();

    std::vector<float> k_ref = k_all;
    std::vector<float> v_ref = v_all;
    quantize_fp8_ref(fmt, k_ref, v_ref);

    const auto ref_sparse =
        cpu_gqa_ref(q_dec, k_ref, v_ref, &gate_dec, k_d, k_hq * k_d, m_decode, dec_pos0, k_hq,
                    k_hkv, k_d, &sparse_keys);
    const auto got_sparse = bf16_download(d_out_dec);
    const double sp_rel = rel_l2(got_sparse, ref_sparse);
    const double sp_cos = cosine(got_sparse, ref_sparse);
    check_gqa_accuracy(fmt, sp_rel, sp_cos);

    std::printf("  qsa_sparse_%s ctx=%d budget=%d m=%d: pool_diff=%.5f rel=%.5f cos=%.6f\n",
                std::string(kv::name_of(fmt)).c_str(), ctx_len, budget, m_decode, max_pool_diff,
                sp_rel, sp_cos);
}

void test_qsa_tc_and_sparse_prefill(const GpuContext& gpu, kv::Format fmt, int total_ctx,
                                    int pos0, int budget, bool with_gate, uint64_t seed) {
    Rng rng(seed);
    const int tokens = total_ctx - pos0;
    const int top_blocks = budget / k_qsa_r;
    const int max_blocks = (total_ctx + k_qsa_r - 1) / k_qsa_r;
    constexpr int k_rotary = 64;
    constexpr float k_theta = 10000000.0f;
    constexpr float k_eps = 1e-6f;

    const auto k_idx_raw = randn_bf16(rng, static_cast<std::size_t>(total_ctx) * k_qsa_d, 0.7);
    const auto k_norm_w = randn(rng, k_qsa_d, 0.25, 1.0);
    const auto q_idx = randn_bf16(rng, static_cast<std::size_t>(tokens) * k_qsa_hq * k_qsa_d, 0.7);

    DeviceArray<uint16_t> d_k_idx_raw(to_bf16(k_idx_raw));
    DeviceArray<float> d_k_norm_w(k_norm_w);
    DeviceArray<float> d_k_tail(static_cast<std::size_t>(k_qsa_r) * k_qsa_d);
    DeviceArray<uint8_t> d_k_pool(static_cast<std::size_t>(max_blocks) * k_qsa_d);

    attn::QsaIndexAppend app{};
    app.k_raw = d_k_idx_raw.get();
    app.k_norm_weight = d_k_norm_w.get();
    app.norm_eps = k_eps;
    app.rotary_dim = k_rotary;
    app.rope_theta = k_theta;
    app.head_dim = k_qsa_d;
    app.compress_ratio = k_qsa_r;
    app.tokens = total_ctx;
    app.pos0 = 0;
    app.k_raw_tail = d_k_tail.get();
    app.k_pool_fp8 = d_k_pool.get();
    attn::qsa_index_append(app, gpu.stream.get());

    DeviceArray<uint16_t> d_q_idx(to_bf16(q_idx));
    const std::size_t sel_scratch_b = attn::qsa_index_select_scratch_bytes(tokens, max_blocks);
    DeviceArray<uint8_t> d_sel_scratch(sel_scratch_b);
    DeviceArray<int32_t> d_sel_blocks(static_cast<std::size_t>(tokens) * top_blocks);
    DeviceArray<int32_t> d_sel_counts(tokens);

    attn::QsaIndexSelect sel{};
    sel.q_idx = d_q_idx.get();
    sel.k_pool_fp8 = d_k_pool.get();
    sel.m = tokens;
    sel.q_heads = k_qsa_hq;
    sel.head_dim = k_qsa_d;
    sel.compress_ratio = k_qsa_r;
    sel.budget_tokens = budget;
    sel.pos0 = pos0;
    sel.max_blocks = max_blocks;
    sel.scratch = d_sel_scratch.get();
    sel.scratch_bytes = sel_scratch_b;
    sel.selected_blocks = d_sel_blocks.get();
    sel.selected_counts = d_sel_counts.get();
    attn::qsa_index_select(sel, gpu.stream.get());
    gpu.sync();

    const auto got_pool_fp8 = d_k_pool.download();
    const auto got_sel_blocks = d_sel_blocks.download();
    const auto got_sel_counts = d_sel_counts.download();

    const int full_blocks = total_ctx / k_qsa_r;
    std::vector<std::array<double, k_qsa_d>> pool_f64(static_cast<std::size_t>(full_blocks));
    for (int b = 0; b < full_blocks; ++b) {
        for (int d = 0; d < k_qsa_d; ++d) {
            pool_f64[static_cast<std::size_t>(b)][d] = static_cast<double>(
                fp8_e4m3_to_f32(got_pool_fp8[static_cast<std::size_t>(b) * k_qsa_d + d]));
        }
    }

    std::vector<std::vector<int>> sparse_keys(static_cast<std::size_t>(tokens));
    for (int mi = 0; mi < tokens; ++mi) {
        const int ctx_mi = pos0 + mi + 1;
        const int n_vis_blocks = ctx_mi / k_qsa_r;
        const int k_expect = std::min(n_vis_blocks, top_blocks);
        SEPPIA_TEST_EQ(got_sel_counts[static_cast<std::size_t>(mi)], k_expect);
        const int32_t* const got_row =
            got_sel_blocks.data() + static_cast<std::size_t>(mi) * top_blocks;
        if (mi < 4 || mi == tokens - 1 || mi == tokens / 2) {
            verify_qsa_topk_row(q_idx, pool_f64, mi, n_vis_blocks, got_row, k_expect, false);
        }

        if (ctx_mi <= budget) {
            sparse_keys[static_cast<std::size_t>(mi)].resize(static_cast<std::size_t>(ctx_mi));
            std::iota(sparse_keys[static_cast<std::size_t>(mi)].begin(),
                      sparse_keys[static_cast<std::size_t>(mi)].end(), 0);
        } else {
            for (int i = 0; i < top_blocks; ++i) {
                const int blk = got_row[i];
                SEPPIA_TEST_CHECK(blk >= 0 && blk < n_vis_blocks);
                for (int r = 0; r < k_qsa_r; ++r) {
                    sparse_keys[static_cast<std::size_t>(mi)].push_back(blk * k_qsa_r + r);
                }
            }
            for (int t = n_vis_blocks * k_qsa_r; t < ctx_mi; ++t) {
                sparse_keys[static_cast<std::size_t>(mi)].push_back(t);
            }
        }
    }

    const attn::GqaShape shape{.q_heads = k_hq, .kv_heads = k_hkv, .head_dim = k_d};
    const auto k_all = randn_bf16(rng, static_cast<std::size_t>(total_ctx) * k_hkv * k_d, 0.5);
    const auto v_all = randn_bf16(rng, static_cast<std::size_t>(total_ctx) * k_hkv * k_d, 0.5);
    const auto q_pre = randn_bf16(rng, static_cast<std::size_t>(tokens) * k_hq * k_d, 0.5);
    const auto gate_pre = randn_bf16(rng, static_cast<std::size_t>(tokens) * k_hq * k_d, 1.0);

    DeviceArray<uint16_t> d_k_in(to_bf16(k_all));
    DeviceArray<uint16_t> d_v_in(to_bf16(v_all));
    DeviceArray<uint16_t> d_q_pre(to_bf16(q_pre));
    DeviceArray<uint16_t> d_gate_pre(to_bf16(gate_pre));
    DeviceArray<uint16_t> d_out_pre(static_cast<std::size_t>(tokens) * k_hq * k_d);

    PackedKv kv_buf(fmt, total_ctx, k_hkv, k_d);
    kv_buf.pack_all(gpu, fmt, d_k_in.get(), d_v_in.get(), total_ctx, shape);

    attn::GqaPrefill pre{};
    pre.q = d_q_pre.get();
    pre.gate = with_gate ? d_gate_pre.get() : nullptr;
    pre.format = fmt;
    kv_buf.bind(pre);
    pre.tokens = tokens;
    pre.pos0 = pos0;
    pre.kv_len = total_ctx;
    pre.selected_blocks = d_sel_blocks.get();
    pre.top_blocks = top_blocks;
    pre.compress_ratio = k_qsa_r;
    pre.budget_tokens = budget;
    pre.out = d_out_pre.get();
    pre.shape = shape;
    attn::gqa_prefill(pre, gpu.stream.get());
    gpu.sync();

    std::vector<float> k_ref = k_all;
    std::vector<float> v_ref = v_all;
    quantize_fp8_ref(fmt, k_ref, v_ref);

    const auto ref_pre =
        cpu_gqa_ref(q_pre, k_ref, v_ref, with_gate ? &gate_pre : nullptr, k_d, k_hq * k_d, tokens,
                    pos0, k_hq, k_hkv, k_d, &sparse_keys);
    const auto got_pre = bf16_download(d_out_pre);
    const double rel = rel_l2(got_pre, ref_pre);
    const double cos = cosine(got_pre, ref_pre);
    check_gqa_accuracy(fmt, rel, cos);
    std::printf("  gqa_sparse_pre_%s ctx=%d pos0=%d T=%d budget=%d gate=%d: rel=%.5f cos=%.6f\n",
                std::string(kv::name_of(fmt)).c_str(), total_ctx, pos0, tokens, budget,
                with_gate ? 1 : 0, rel, cos);
}


void test_gqa_seal_step_multilayer(const GpuContext& gpu, kv::Format fmt, int layers,
                                   uint64_t seed) {
    SEPPIA_TEST_CHECK(layers > 16 && layers <= kv::k_max_full_visits);
    Rng rng(seed);
    const attn::GqaShape shape{.q_heads = k_hq, .kv_heads = k_hkv, .head_dim = k_d};
    constexpr int k_max_ctx = 640;
    const std::size_t win_elems = attn::gqa_seal_win_bytes(k_hkv, k_d) / 2;

    std::vector<SealBuffers> batched;
    std::vector<SealBuffers> single;
    batched.reserve(static_cast<std::size_t>(layers));
    single.reserve(static_cast<std::size_t>(layers));
    for (int l = 0; l < layers; ++l) {
        batched.emplace_back(fmt, k_max_ctx, k_hkv, k_d);
        single.emplace_back(fmt, k_max_ctx, k_hkv, k_d);
        const auto kw = to_bf16(randn_bf16(rng, win_elems, 0.5));
        const auto vw = to_bf16(randn_bf16(rng, win_elems, 0.5));
        batched.back().k_win.upload(kw);
        batched.back().v_win.upload(vw);
        single.back().k_win.upload(kw);
        single.back().v_win.upload(vw);
    }

    DeviceArray<int64_t> d_pos(1);
    for (int64_t p0 : {int64_t{592}, int64_t{600}}) {
        d_pos.upload(std::vector<int64_t>{p0});
        attn::GqaSealStep sb{};
        sb.format = fmt;
        sb.pos = d_pos.get();
        sb.m = 8;
        sb.layers = layers;
        sb.shape = shape;
        for (int l = 0; l < layers; ++l) {
            const auto li = static_cast<std::size_t>(l);
            sb.k_cache[l] = batched[li].k_cache.get();
            sb.v_cache[l] = batched[li].v_cache.get();
            sb.aux_cache[l] = batched[li].aux_cache.get();
            sb.k_win[l] = batched[li].k_win.get();
            sb.v_win[l] = batched[li].v_win.get();
        }
        attn::gqa_seal_step(sb, gpu.stream.get());

        for (int l = 0; l < layers; ++l) {
            const auto li = static_cast<std::size_t>(l);
            attn::GqaSealStep s1{};
            s1.format = fmt;
            s1.pos = d_pos.get();
            s1.m = 8;
            s1.layers = 1;
            s1.shape = shape;
            s1.k_cache[0] = single[li].k_cache.get();
            s1.v_cache[0] = single[li].v_cache.get();
            s1.aux_cache[0] = single[li].aux_cache.get();
            s1.k_win[0] = single[li].k_win.get();
            s1.v_win[0] = single[li].v_win.get();
            attn::gqa_seal_step(s1, gpu.stream.get());
        }
        gpu.sync();
    }

    for (int l = 0; l < layers; ++l) {
        const auto li = static_cast<std::size_t>(l);
        const auto got_k = batched[li].k_cache.download();
        const auto got_v = batched[li].v_cache.download();
        const auto got_a = batched[li].aux_cache.download();
        SEPPIA_TEST_CHECK(std::any_of(got_k.begin(), got_k.end(), [](uint8_t b) { return b != 0; }));
        SEPPIA_TEST_CHECK(got_k == single[li].k_cache.download());
        SEPPIA_TEST_CHECK(got_v == single[li].v_cache.download());
        SEPPIA_TEST_CHECK(got_a == single[li].aux_cache.download());
    }
}

void test_gqa_seal_chunked_and_multiturn(const GpuContext& gpu, kv::Format fmt, uint64_t seed) {
    Rng rng(seed);
    const attn::GqaShape shape{.q_heads = k_hq, .kv_heads = k_hkv, .head_dim = k_d};
    constexpr int k_c0 = 237;
    constexpr int k_c1 = 363;
    constexpr int k_dec_steps = 17;
    constexpr int k_c2 = 128;
    constexpr int k_total_ctx = k_c0 + k_c1 + k_dec_steps + k_c2;

    const auto k_all = randn_bf16(rng, static_cast<std::size_t>(k_total_ctx) * k_hkv * k_d, 0.5);
    const auto v_all = randn_bf16(rng, static_cast<std::size_t>(k_total_ctx) * k_hkv * k_d, 0.5);
    const auto q_turn2 = randn_bf16(rng, static_cast<std::size_t>(k_c2) * k_hq * k_d, 0.5);

    DeviceArray<uint16_t> d_k(to_bf16(k_all));
    DeviceArray<uint16_t> d_v(to_bf16(v_all));
    DeviceArray<uint16_t> d_q(to_bf16(q_turn2));
    DeviceArray<uint16_t> d_out_auto(static_cast<std::size_t>(k_c2) * k_hq * k_d);
    DeviceArray<uint16_t> d_out_ws(static_cast<std::size_t>(k_c2) * k_hq * k_d);

    PackedKv kv_buf(fmt, k_total_ctx, k_hkv, k_d);

    auto pack_chunk = [&](int pos0, int toks) {
        attn::GqaPackKv pk{};
        pk.format = fmt;
        pk.k = d_k.get() + static_cast<std::size_t>(pos0) * k_hkv * k_d;
        pk.v = d_v.get() + static_cast<std::size_t>(pos0) * k_hkv * k_d;
        pk.tokens = toks;
        pk.pos0 = pos0;
        pk.shape = shape;
        kv_buf.bind(pk);
        attn::gqa_pack_kv(pk, gpu.stream.get());
    };

    pack_chunk(0, k_c0);
    pack_chunk(k_c0, k_c1);

    DeviceArray<int64_t> d_pos(1);
    for (int p = k_c0 + k_c1; p < k_c0 + k_c1 + k_dec_steps; ++p) {
        d_pos.upload(std::vector<int64_t>{p});
        attn::GqaPackKv dp{};
        dp.format = fmt;
        dp.k = d_k.get() + static_cast<std::size_t>(p) * k_hkv * k_d;
        dp.v = d_v.get() + static_cast<std::size_t>(p) * k_hkv * k_d;
        dp.tokens = 1;
        dp.pos_dev = d_pos.get();
        dp.shape = shape;
        kv_buf.bind(dp);
        attn::gqa_pack_kv(dp, gpu.stream.get());

        attn::GqaSealStep st{};
        st.format = fmt;
        st.pos = d_pos.get();
        st.m = 1;
        st.layers = 1;
        st.k_cache[0] = kv_buf.seal->k_cache.get();
        st.v_cache[0] = kv_buf.seal->v_cache.get();
        st.aux_cache[0] = kv_buf.seal->aux_cache.get();
        st.k_win[0] = kv_buf.seal->k_win.get();
        st.v_win[0] = kv_buf.seal->v_win.get();
        st.shape = shape;
        attn::gqa_seal_step(st, gpu.stream.get());
        gpu.sync();
    }

    const int turn2_pos0 = k_c0 + k_c1 + k_dec_steps;
    pack_chunk(turn2_pos0, k_c2);

    attn::GqaPrefill pre{};
    pre.q = d_q.get();
    pre.format = fmt;
    kv_buf.bind(pre);
    pre.tokens = k_c2;
    pre.pos0 = turn2_pos0;
    pre.kv_len = k_total_ctx;
    pre.out = d_out_auto.get();
    pre.shape = shape;
    attn::gqa_prefill(pre, gpu.stream.get());

    const std::size_t ws_b = attn::gqa_prefill_scratch_bytes(fmt, k_total_ctx, shape);
    SEPPIA_TEST_CHECK(ws_b > 0);
    DeviceArray<uint8_t> d_ws(ws_b);
    pre.scratch = d_ws.get();
    pre.scratch_bytes = ws_b;
    pre.out = d_out_ws.get();
    attn::gqa_prefill(pre, gpu.stream.get());
    gpu.sync();

    const auto got_auto_u16 = d_out_auto.download();
    const auto got_ws_u16 = d_out_ws.download();
    SEPPIA_TEST_CHECK(got_auto_u16 == got_ws_u16);

    const auto ref =
        cpu_gqa_ref(q_turn2, k_all, v_all, nullptr, k_d, k_hq * k_d, k_c2, turn2_pos0, k_hq, k_hkv,
                    k_d, nullptr);
    const auto got = bf16_download(d_out_ws);
    const double rel = rel_l2(got, ref);
    const double cos = cosine(got, ref);
    check_gqa_accuracy(fmt, rel, cos);
    std::printf("  gqa_multiturn_%s ctx=%d: rel=%.5f cos=%.6f (auto==ws exact)\n",
                std::string(kv::name_of(fmt)).c_str(), k_total_ctx, rel, cos);
}

void test_gqa_short_ctx_decode(const GpuContext& gpu, kv::Format fmt, int total_ctx, int m_decode,
                               bool use_pos_dev, uint64_t seed) {
    Rng rng(seed);
    const attn::GqaShape shape{.q_heads = k_hq, .kv_heads = k_hkv, .head_dim = k_d};
    const auto k_all = randn_bf16(rng, static_cast<std::size_t>(total_ctx) * k_hkv * k_d, 0.5);
    const auto v_all = randn_bf16(rng, static_cast<std::size_t>(total_ctx) * k_hkv * k_d, 0.5);
    const auto q_dec = randn_bf16(rng, static_cast<std::size_t>(m_decode) * k_hq * k_d, 0.5);

    DeviceArray<uint16_t> d_k(to_bf16(k_all));
    DeviceArray<uint16_t> d_v(to_bf16(v_all));
    DeviceArray<uint16_t> d_q(to_bf16(q_dec));
    DeviceArray<uint16_t> d_out(static_cast<std::size_t>(m_decode) * k_hq * k_d);

    PackedKv kv_buf(fmt, total_ctx, k_hkv, k_d);
    kv_buf.pack_all(gpu, fmt, d_k.get(), d_v.get(), total_ctx, shape);

    const std::size_t scratch_b = attn::gqa_decode_scratch_bytes(m_decode, shape);
    DeviceArray<uint8_t> d_scratch(scratch_b);
    const int dec_pos0 = total_ctx - m_decode;
    DeviceArray<int64_t> d_pos(std::vector<int64_t>{dec_pos0});

    attn::GqaDecode dec{};
    dec.q = d_q.get();
    dec.m = m_decode;
    dec.format = fmt;
    kv_buf.bind(dec);
    dec.pos0 = use_pos_dev ? 0 : dec_pos0;
    dec.pos_dev = use_pos_dev ? d_pos.get() : nullptr;
    dec.max_ctx_tokens = 32768;
    dec.scratch = d_scratch.get();
    dec.scratch_bytes = scratch_b;
    dec.out = d_out.get();
    dec.shape = shape;
    attn::gqa_decode(dec, gpu.stream.get());
    gpu.sync();

    auto k_ref = k_all;
    auto v_ref = v_all;
    quantize_fp8_ref(fmt, k_ref, v_ref);
    const auto ref =
        cpu_gqa_ref(q_dec, k_ref, v_ref, nullptr, k_d, k_hq * k_d, m_decode, dec_pos0, k_hq, k_hkv,
                    k_d, nullptr);
    const auto got = bf16_download(d_out);
    const double rel = rel_l2(got, ref);
    const double cos = cosine(got, ref);
    check_gqa_accuracy(fmt, rel, cos);
    std::printf("  gqa_short_dec_%s ctx=%d m=%d pos_dev=%d: rel=%.5f cos=%.6f\n",
                std::string(kv::name_of(fmt)).c_str(), total_ctx, m_decode, use_pos_dev ? 1 : 0,
                rel, cos);
}

template <class Fn>
double bench_ms(const GpuContext& gpu, Fn&& fn, int warmup = 5, int iters = 20) {
    for (int i = 0; i < warmup; ++i) fn();
    gpu.sync();
    cudaEvent_t ev0{};
    cudaEvent_t ev1{};
    SEPPIA_TEST_CHECK(cudaEventCreate(&ev0) == cudaSuccess);
    SEPPIA_TEST_CHECK(cudaEventCreate(&ev1) == cudaSuccess);
    SEPPIA_TEST_CHECK(cudaEventRecord(ev0, gpu.stream.get()) == cudaSuccess);
    for (int i = 0; i < iters; ++i) fn();
    SEPPIA_TEST_CHECK(cudaEventRecord(ev1, gpu.stream.get()) == cudaSuccess);
    SEPPIA_TEST_CHECK(cudaEventSynchronize(ev1) == cudaSuccess);
    float ms = 0.0f;
    SEPPIA_TEST_CHECK(cudaEventElapsedTime(&ms, ev0, ev1) == cudaSuccess);
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    return static_cast<double>(ms) / static_cast<double>(iters);
}

void run_benchmarks(const GpuContext& gpu) {
    constexpr int k_budget = 2048;
    constexpr int k_top_blocks = k_budget / k_qsa_r;
    const attn::GqaShape shape{.q_heads = k_hq, .kv_heads = k_hkv, .head_dim = k_d};
    Rng rng(777);

    std::printf("BENCH kernels_gqa_qsa (head_dim=%d q=%d kv=%d budget=%d)\n", k_d, k_hq, k_hkv,
                k_budget);
    for (int T : {512, 2048, 4096}) {
        const auto q_h = randn_bf16(rng, static_cast<std::size_t>(T) * k_hq * k_d, 0.5);
        const auto k_h = randn_bf16(rng, static_cast<std::size_t>(T) * k_hkv * k_d, 0.5);
        const auto v_h = randn_bf16(rng, static_cast<std::size_t>(T) * k_hkv * k_d, 0.5);
        const auto g_h = randn_bf16(rng, static_cast<std::size_t>(T) * k_hq * k_d, 1.0);
        DeviceArray<uint16_t> d_q(to_bf16(q_h));
        DeviceArray<uint16_t> d_k_in(to_bf16(k_h));
        DeviceArray<uint16_t> d_v_in(to_bf16(v_h));
        DeviceArray<uint16_t> d_g(to_bf16(g_h));
        DeviceArray<uint16_t> d_out(static_cast<std::size_t>(T) * k_hq * k_d);

        const int max_blocks = (T + k_qsa_r - 1) / k_qsa_r;
        const auto q_idx_h = randn_bf16(rng, static_cast<std::size_t>(T) * k_qsa_hq * k_qsa_d, 0.7);
        const auto k_idx_h = randn_bf16(rng, static_cast<std::size_t>(T) * k_qsa_d, 0.7);
        DeviceArray<uint16_t> d_q_idx(to_bf16(q_idx_h));
        DeviceArray<uint16_t> d_k_idx(to_bf16(k_idx_h));
        DeviceArray<float> d_k_tail(static_cast<std::size_t>(k_qsa_r) * k_qsa_d);
        DeviceArray<uint8_t> d_k_pool(static_cast<std::size_t>(max_blocks) * k_qsa_d);
        DeviceArray<int32_t> d_sel_blocks(static_cast<std::size_t>(T) * k_top_blocks);
        const std::size_t sel_ws_b = attn::qsa_index_select_scratch_bytes(T, max_blocks);
        DeviceArray<uint8_t> d_sel_ws(sel_ws_b);

        attn::QsaIndexAppend app{};
        app.k_raw = d_k_idx.get();
        app.rotary_dim = 64;
        app.head_dim = k_qsa_d;
        app.compress_ratio = k_qsa_r;
        app.tokens = T;
        app.k_raw_tail = d_k_tail.get();
        app.k_pool_fp8 = d_k_pool.get();
        attn::qsa_index_append(app, gpu.stream.get());

        const double qsa_full_ms = bench_ms(gpu, [&] {
            attn::QsaIndexSelect sel{};
            sel.q_idx = d_q_idx.get();
            sel.k_pool_fp8 = d_k_pool.get();
            sel.m = T;
            sel.q_heads = k_qsa_hq;
            sel.head_dim = k_qsa_d;
            sel.compress_ratio = k_qsa_r;
            sel.budget_tokens = k_budget;
            sel.pos0 = 0;
            sel.max_blocks = max_blocks;
            sel.scratch = d_sel_ws.get();
            sel.scratch_bytes = sel_ws_b;
            sel.selected_blocks = d_sel_blocks.get();
            attn::qsa_index_select(sel, gpu.stream.get());
        });

        const double qsa_s16_ms = bench_ms(gpu, [&] {
            for (int off = 0; off < T; off += 16) {
                const int m_sub = std::min(16, T - off);
                attn::QsaIndexSelect sel{};
                sel.q_idx = d_q_idx.get() + static_cast<std::size_t>(off) * k_qsa_hq * k_qsa_d;
                sel.k_pool_fp8 = d_k_pool.get();
                sel.m = m_sub;
                sel.q_heads = k_qsa_hq;
                sel.head_dim = k_qsa_d;
                sel.compress_ratio = k_qsa_r;
                sel.budget_tokens = k_budget;
                sel.pos0 = off;
                sel.max_blocks = max_blocks;
                sel.scratch = d_sel_ws.get();
                sel.scratch_bytes = sel_ws_b;
                sel.selected_blocks =
                    d_sel_blocks.get() + static_cast<std::size_t>(off) * k_top_blocks;
                attn::qsa_index_select(sel, gpu.stream.get());
            }
        });

        for (kv::Format fmt : {kv::Format::bf16, kv::Format::seal2}) {
            PackedKv kv_buf(fmt, T, k_hkv, k_d);
            kv_buf.pack_all(gpu, fmt, d_k_in.get(), d_v_in.get(), T, shape);

            const bool use_sparse = T > k_budget;
            const double pre_ms = bench_ms(gpu, [&] {
                attn::GqaPrefill pre{};
                pre.q = d_q.get();
                pre.gate = d_g.get();
                pre.format = fmt;
                kv_buf.bind(pre);
                pre.tokens = T;
                pre.pos0 = 0;
                pre.kv_len = T;
                pre.selected_blocks = use_sparse ? d_sel_blocks.get() : nullptr;
                pre.top_blocks = use_sparse ? k_top_blocks : 0;
                pre.compress_ratio = k_qsa_r;
                pre.budget_tokens = k_budget;
                pre.out = d_out.get();
                pre.shape = shape;
                attn::gqa_prefill(pre, gpu.stream.get());
            });
            std::printf("  T=%4d %-5s (%s): gqa_prefill=%.3f ms\n", T,
                        std::string(kv::name_of(fmt)).c_str(), use_sparse ? "sparse" : "dense ",
                        pre_ms);
        }
        std::printf("  T=%4d qsa_select: full_m=%.3f ms  slice16=%.3f ms\n", T, qsa_full_ms,
                    qsa_s16_ms);
    }

    {
        constexpr int k_chunks = 4;
        constexpr int k_chunk = 1024;
        constexpr int k_tot = k_chunks * k_chunk;
        const auto k_h = randn_bf16(rng, static_cast<std::size_t>(k_tot) * k_hkv * k_d, 0.5);
        const auto v_h = randn_bf16(rng, static_cast<std::size_t>(k_tot) * k_hkv * k_d, 0.5);
        DeviceArray<uint16_t> d_k(to_bf16(k_h));
        DeviceArray<uint16_t> d_v(to_bf16(v_h));
        PackedKv kv_buf(kv::Format::seal2, k_tot, k_hkv, k_d);
        const double pack_ms = bench_ms(gpu, [&] {
            for (int c = 0; c < k_chunks; ++c) {
                attn::GqaPackKv pk{};
                pk.format = kv::Format::seal2;
                pk.k = d_k.get() + static_cast<std::size_t>(c * k_chunk) * k_hkv * k_d;
                pk.v = d_v.get() + static_cast<std::size_t>(c * k_chunk) * k_hkv * k_d;
                pk.tokens = k_chunk;
                pk.pos0 = c * k_chunk;
                pk.shape = shape;
                kv_buf.bind(pk);
                attn::gqa_pack_kv(pk, gpu.stream.get());
            }
        });
        std::printf("  pack_kv seal2 4x1024 (1 layer): %.3f ms (10 layers est: %.2f ms)\n", pack_ms,
                    pack_ms * 10.0);

        for (int ctx : {128, 256, 2048}) {
            for (int m : {1, 8}) {
                const auto q_h = randn_bf16(rng, static_cast<std::size_t>(m) * k_hq * k_d, 0.5);
                DeviceArray<uint16_t> d_q(to_bf16(q_h));
                DeviceArray<uint16_t> d_o(static_cast<std::size_t>(m) * k_hq * k_d);
                const std::size_t sc_b = attn::gqa_decode_scratch_bytes(m, shape);
                DeviceArray<uint8_t> d_sc(sc_b);
                DeviceArray<int64_t> d_pos(std::vector<int64_t>{ctx - m});
                const double dec_dev_ms = bench_ms(gpu, [&] {
                    attn::GqaDecode dec{};
                    dec.q = d_q.get();
                    dec.m = m;
                    dec.format = kv::Format::seal2;
                    kv_buf.bind(dec);
                    dec.pos_dev = d_pos.get();
                    dec.max_ctx_tokens = 32768;
                    dec.scratch = d_sc.get();
                    dec.scratch_bytes = sc_b;
                    dec.out = d_o.get();
                    dec.shape = shape;
                    attn::gqa_decode(dec, gpu.stream.get());
                });
                const double dec_host_ms = bench_ms(gpu, [&] {
                    attn::GqaDecode dec{};
                    dec.q = d_q.get();
                    dec.m = m;
                    dec.format = kv::Format::seal2;
                    kv_buf.bind(dec);
                    dec.pos0 = ctx - m;
                    dec.scratch = d_sc.get();
                    dec.scratch_bytes = sc_b;
                    dec.out = d_o.get();
                    dec.shape = shape;
                    attn::gqa_decode(dec, gpu.stream.get());
                });
                std::printf(
                    "  gqa_decode seal2 ctx=%4d M=%d: pos_dev=%.4f ms (10L=%.3f ms) host=%.4f ms\n",
                    ctx, m, dec_dev_ms, dec_dev_ms * 10.0, dec_host_ms);
            }
        }

        PackedKv bf16_buf(kv::Format::bf16, k_tot, k_hkv, k_d);
        bf16_buf.pack_all(gpu, kv::Format::bf16, d_k.get(), d_v.get(), k_tot, shape);
        for (int ctx : {128, 256, 2048}) {
            for (int m : {1, 8}) {
                const auto q_h = randn_bf16(rng, static_cast<std::size_t>(m) * k_hq * k_d, 0.5);
                DeviceArray<uint16_t> d_q(to_bf16(q_h));
                DeviceArray<uint16_t> d_o(static_cast<std::size_t>(m) * k_hq * k_d);
                const std::size_t sc_b = attn::gqa_decode_scratch_bytes(m, shape);
                DeviceArray<uint8_t> d_sc(sc_b);
                DeviceArray<int64_t> d_pos(std::vector<int64_t>{ctx - m});
                const double dec_dev_ms = bench_ms(gpu, [&] {
                    attn::GqaDecode dec{};
                    dec.q = d_q.get();
                    dec.m = m;
                    dec.format = kv::Format::bf16;
                    bf16_buf.bind(dec);
                    dec.pos_dev = d_pos.get();
                    dec.max_ctx_tokens = 32768;
                    dec.scratch = d_sc.get();
                    dec.scratch_bytes = sc_b;
                    dec.out = d_o.get();
                    dec.shape = shape;
                    attn::gqa_decode(dec, gpu.stream.get());
                });
                std::printf("  gqa_decode bf16  ctx=%4d M=%d: pos_dev=%.4f ms (10L=%.3f ms)\n",
                            ctx, m, dec_dev_ms, dec_dev_ms * 10.0);
            }
        }

        std::vector<int32_t> h_sel(static_cast<std::size_t>(8) * k_top_blocks);
        for (int mi = 0; mi < 8; ++mi) {
            for (int bi = 0; bi < k_top_blocks; ++bi) {
                h_sel[static_cast<std::size_t>(mi) * k_top_blocks + bi] = (bi * 2) % (k_tot / k_qsa_r);
            }
        }
        DeviceArray<int32_t> d_sel(h_sel);
        for (kv::Format fmt : {kv::Format::bf16, kv::Format::seal2}) {
            const PackedKv& buf = (fmt == kv::Format::bf16) ? bf16_buf : kv_buf;
            for (int m : {1, 8}) {
                const auto q_h = randn_bf16(rng, static_cast<std::size_t>(m) * k_hq * k_d, 0.5);
                DeviceArray<uint16_t> d_q(to_bf16(q_h));
                DeviceArray<uint16_t> d_o(static_cast<std::size_t>(m) * k_hq * k_d);
                const std::size_t sc_b = attn::gqa_decode_scratch_bytes(m, shape);
                DeviceArray<uint8_t> d_sc(sc_b);
                DeviceArray<int64_t> d_pos(std::vector<int64_t>{k_tot - m});
                const double sp_ms = bench_ms(gpu, [&] {
                    attn::GqaDecode dec{};
                    dec.q = d_q.get();
                    dec.m = m;
                    dec.format = fmt;
                    buf.bind(dec);
                    dec.pos_dev = d_pos.get();
                    dec.max_ctx_tokens = 524288;
                    dec.selected_blocks = d_sel.get();
                    dec.top_blocks = k_top_blocks;
                    dec.compress_ratio = k_qsa_r;
                    dec.budget_tokens = k_budget;
                    dec.scratch = d_sc.get();
                    dec.scratch_bytes = sc_b;
                    dec.out = d_o.get();
                    dec.shape = shape;
                    attn::gqa_decode(dec, gpu.stream.get());
                });
                std::printf("  gqa_decode %-5s sparse(2048) M=%d: %.4f ms (10L=%.3f ms)\n",
                            std::string(kv::name_of(fmt)).c_str(), m, sp_ms, sp_ms * 10.0);
            }
        }

        for (int ctx : {229376, 524288}) {
            const int n_blocks = ctx / k_qsa_r;
            std::vector<uint8_t> h_pool(static_cast<std::size_t>(n_blocks) * k_qsa_d);
            uint64_t hst = 0x9E3779B97F4A7C15ULL ^ static_cast<uint64_t>(ctx);
            for (std::size_t i = 0; i < h_pool.size(); ++i) {
                hst ^= hst >> 12;
                hst ^= hst << 25;
                hst ^= hst >> 27;
                h_pool[i] = static_cast<uint8_t>((hst * 0x2545F4914F6CDD1DULL) >> 57) & 0x7Eu;
            }
            DeviceArray<uint8_t> d_pool(h_pool);
            for (int m : {1, 7, 8}) {
                const auto qi_h = randn_bf16(rng, static_cast<std::size_t>(m) * k_qsa_hq * k_qsa_d, 0.7);
                DeviceArray<uint16_t> d_qi(to_bf16(qi_h));
                DeviceArray<int64_t> d_pos(std::vector<int64_t>{ctx - m});
                const std::size_t ws_b = attn::qsa_index_select_scratch_bytes(m, n_blocks);
                DeviceArray<uint8_t> d_ws(ws_b);
                DeviceArray<int32_t> d_sb(static_cast<std::size_t>(m) * k_top_blocks);
                const double idx_ms = bench_ms(gpu, [&] {
                    attn::QsaIndexSelect sel{};
                    sel.q_idx = d_qi.get();
                    sel.k_pool_fp8 = d_pool.get();
                    sel.m = m;
                    sel.q_heads = k_qsa_hq;
                    sel.head_dim = k_qsa_d;
                    sel.compress_ratio = k_qsa_r;
                    sel.budget_tokens = k_budget;
                    sel.pos_dev = d_pos.get();
                    sel.max_blocks = n_blocks;
                    sel.scratch = d_ws.get();
                    sel.scratch_bytes = ws_b;
                    sel.selected_blocks = d_sb.get();
                    attn::qsa_index_select(sel, gpu.stream.get());
                });
                std::printf("  qsa_select ctx=%6d M=%d: %.4f ms (10L=%.3f ms)\n", ctx, m, idx_ms,
                            idx_ms * 10.0);
            }
        }
    }
}

void test_qsa_persistent_grid_stride(const GpuContext& gpu, int m, int n_blocks, int budget,
                                     uint64_t seed) {
    Rng rng(seed);
    const int top_blocks = budget / k_qsa_r;
    const auto q_idx = randn_bf16(rng, static_cast<std::size_t>(m) * k_qsa_hq * k_qsa_d, 0.7);
    const auto pool_f = randn_bf16(rng, static_cast<std::size_t>(n_blocks) * k_qsa_d, 0.7);
    std::vector<uint8_t> pool_fp8(pool_f.size());
    std::vector<std::array<double, k_qsa_d>> ref_pool(static_cast<std::size_t>(n_blocks));
    for (int b = 0; b < n_blocks; ++b) {
        for (int d = 0; d < k_qsa_d; ++d) {
            const uint8_t enc = f32_to_e4m3(pool_f[static_cast<std::size_t>(b) * k_qsa_d + d]);
            pool_fp8[static_cast<std::size_t>(b) * k_qsa_d + d] = enc;
            ref_pool[static_cast<std::size_t>(b)][d] = static_cast<double>(fp8_e4m3_to_f32(enc));
        }
    }

    const int64_t pos0 = static_cast<int64_t>(n_blocks) * k_qsa_r - m;
    DeviceArray<uint16_t> d_q(to_bf16(q_idx));
    DeviceArray<uint8_t> d_pool(pool_fp8);
    DeviceArray<int64_t> d_pos(std::vector<int64_t>{pos0});
    const std::size_t ws_b = attn::qsa_index_select_scratch_bytes(m, n_blocks);
    DeviceArray<uint8_t> d_ws(ws_b);
    DeviceArray<int32_t> d_sel(static_cast<std::size_t>(m) * top_blocks);
    DeviceArray<int32_t> d_cnt(m);

    attn::QsaIndexSelect sel{};
    sel.q_idx = d_q.get();
    sel.k_pool_fp8 = d_pool.get();
    sel.m = m;
    sel.q_heads = k_qsa_hq;
    sel.head_dim = k_qsa_d;
    sel.compress_ratio = k_qsa_r;
    sel.budget_tokens = budget;
    sel.pos_dev = d_pos.get();
    sel.max_blocks = n_blocks;
    sel.scratch = d_ws.get();
    sel.scratch_bytes = ws_b;
    sel.selected_blocks = d_sel.get();
    sel.selected_counts = d_cnt.get();
    attn::qsa_index_select(sel, gpu.stream.get());
    gpu.sync();

    const auto got_sel = d_sel.download();
    const auto got_cnt = d_cnt.download();
    for (int mi = 0; mi < m; ++mi) {
        const int n_vis = static_cast<int>((pos0 + mi + 1) / k_qsa_r);
        const int k_exp = std::min(n_vis, top_blocks);
        SEPPIA_TEST_EQ(got_cnt[mi], k_exp);
        verify_qsa_topk_row(q_idx, ref_pool, mi, n_vis,
                            got_sel.data() + static_cast<std::size_t>(mi) * top_blocks, k_exp, true);
    }
    std::printf("  qsa_persistent_stride blocks=%d m=%d budget=%d: PASS\n", n_blocks, m, budget);
}

void test_qsa_fused_topk_exact(const GpuContext& gpu, const char* tag, int m, int n_blocks,
                               int top_blocks, int tie_mode, uint64_t seed,
                               bool sort_output = true) {
    Rng rng(seed);
    const int budget = top_blocks * k_qsa_r;

    std::vector<float> q_idx(static_cast<std::size_t>(m) * k_qsa_hq * k_qsa_d, 0.0f);
    for (int mi = 0; mi < m; ++mi) {
        for (int h = 0; h < k_qsa_hq; ++h) {
            const std::size_t off = (static_cast<std::size_t>(mi) * k_qsa_hq + h) * k_qsa_d;
            if (tie_mode == 0) {
                q_idx[off + h] = static_cast<float>(1 << (mi & 3));
                q_idx[off + 4 + ((mi + h) & 3)] = 0.5f;
            } else {
                q_idx[off + 0] = 1.0f;
            }
        }
    }

    constexpr float k_exact_e4m3[] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                                      8.0f, 10.0f, 12.0f, 14.0f, 16.0f, 20.0f, 24.0f, 28.0f};
    std::vector<uint8_t> pool_fp8(static_cast<std::size_t>(n_blocks) * k_qsa_d, 0u);
    std::vector<std::array<double, k_qsa_d>> ref_pool(static_cast<std::size_t>(n_blocks));
    for (int b = 0; b < n_blocks; ++b) {
        ref_pool[static_cast<std::size_t>(b)].fill(0.0);
        if (tie_mode == 0) {
            for (int d = 0; d < 8; ++d) {
                const float v = k_exact_e4m3[rng.next() & 15u];
                const uint8_t enc = f32_to_e4m3(v);
                pool_fp8[static_cast<std::size_t>(b) * k_qsa_d + d] = enc;
                ref_pool[static_cast<std::size_t>(b)][d] = static_cast<double>(fp8_e4m3_to_f32(enc));
            }
        } else if (tie_mode == 3) {
            pool_fp8[static_cast<std::size_t>(b) * k_qsa_d] = f32_to_e4m3(0.0f);
        } else {
            float v = 1.0f;
            if (tie_mode == 1 && (b % 199 == 7)) {
                v = 4.0f;
            } else if (tie_mode == 2) {
                if (b % 31 == 3 && b < 3100) {
                    v = 4.0f;
                } else if (b < 1400) {
                    v = 2.0f;
                } else {
                    v = 0.5f;
                }
            }
            const uint8_t enc = f32_to_e4m3(v);
            pool_fp8[static_cast<std::size_t>(b) * k_qsa_d] = enc;
            ref_pool[static_cast<std::size_t>(b)][0] = static_cast<double>(fp8_e4m3_to_f32(enc));
        }
    }

    const int64_t pos0 = static_cast<int64_t>(n_blocks) * k_qsa_r - m;
    DeviceArray<uint16_t> d_q(to_bf16(q_idx));
    DeviceArray<uint8_t> d_pool(pool_fp8);
    DeviceArray<int64_t> d_pos(std::vector<int64_t>{pos0});
    const std::size_t ws_b = attn::qsa_index_select_scratch_bytes(m, n_blocks);
    DeviceArray<uint8_t> d_ws(ws_b);
    DeviceArray<int32_t> d_sel(static_cast<std::size_t>(m) * top_blocks);
    DeviceArray<int32_t> d_cnt(m);

    attn::QsaIndexSelect sel{};
    sel.q_idx = d_q.get();
    sel.k_pool_fp8 = d_pool.get();
    sel.m = m;
    sel.q_heads = k_qsa_hq;
    sel.head_dim = k_qsa_d;
    sel.compress_ratio = k_qsa_r;
    sel.budget_tokens = budget;
    sel.pos_dev = d_pos.get();
    sel.max_blocks = n_blocks;
    sel.scratch = d_ws.get();
    sel.scratch_bytes = ws_b;
    sel.selected_blocks = d_sel.get();
    sel.selected_counts = d_cnt.get();
    sel.sort_output = sort_output;
    attn::qsa_index_select(sel, gpu.stream.get());
    gpu.sync();

    const auto got_sel = d_sel.download();
    const auto got_cnt = d_cnt.download();
    const double inv_sqrt_qsa = 1.0 / std::sqrt(static_cast<double>(k_qsa_d));
    for (int mi = 0; mi < m; ++mi) {
        const int n_vis = static_cast<int>((pos0 + mi + 1) / k_qsa_r);
        const int k_exp = std::min(n_vis, top_blocks);
        SEPPIA_TEST_EQ(got_cnt[mi], k_exp);

        std::vector<std::pair<double, int>> scored;
        scored.reserve(static_cast<std::size_t>(n_vis));
        for (int b = 0; b < n_vis; ++b) {
            double total = 0.0;
            for (int h = 0; h < k_qsa_hq; ++h) {
                const std::size_t q_off = (static_cast<std::size_t>(mi) * k_qsa_hq + h) * k_qsa_d;
                double dot = 0.0;
                for (int d = 0; d < 8; ++d) {
                    dot += static_cast<double>(q_idx[q_off + d]) *
                           ref_pool[static_cast<std::size_t>(b)][d];
                }
                if (dot > 0.0) total += dot;
            }
            scored.emplace_back(total * inv_sqrt_qsa, b);
        }
        std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });

        const int32_t* const got_row = got_sel.data() + static_cast<std::size_t>(mi) * top_blocks;
        if (sort_output) {
            for (int i = 0; i < k_exp; ++i) {
                SEPPIA_TEST_EQ(got_row[i], scored[static_cast<std::size_t>(i)].second);
            }
        } else {
            std::vector<int32_t> exp_sorted(static_cast<std::size_t>(k_exp));
            for (int i = 0; i < k_exp; ++i) {
                exp_sorted[static_cast<std::size_t>(i)] = scored[static_cast<std::size_t>(i)].second;
            }
            std::sort(exp_sorted.begin(), exp_sorted.end());
            for (int i = 0; i < k_exp; ++i) {
                SEPPIA_TEST_EQ(got_row[i], exp_sorted[static_cast<std::size_t>(i)]);
            }
        }
    }
    std::printf("  qsa_fused_exact_%s blocks=%d m=%d top=%d sort=%d: PASS (bit-exact)\n", tag,
                n_blocks, m, top_blocks, sort_output ? 1 : 0);
}

void test_qsa_deferred_partial_accept(const GpuContext& gpu, int compress_ratio, int layers,
                                      uint64_t seed) {
    Rng rng(seed);
    constexpr int k_rotary = 64;
    constexpr float k_theta = 10000000.0f;
    constexpr float k_eps = 1e-6f;
    constexpr int k_prefix = 9;
    constexpr int k_max_m = 8;
    const std::array<int, 5> round_accepts = {2, 1, 5, 3, 4};

    int total_acc = k_prefix;
    for (int a : round_accepts) total_acc += a;
    const int max_blocks = (total_acc + k_max_m + compress_ratio - 1) / compress_ratio;

    std::vector<DeviceArray<uint16_t>> d_k_ref;
    std::vector<DeviceArray<uint16_t>> d_k_stash;
    std::vector<DeviceArray<float>> d_norm_w;
    std::vector<DeviceArray<float>> d_tail_ref;
    std::vector<DeviceArray<float>> d_tail_def;
    std::vector<DeviceArray<uint8_t>> d_pool_ref;
    std::vector<DeviceArray<uint8_t>> d_pool_def;
    std::vector<std::vector<uint16_t>> h_k_all(static_cast<std::size_t>(layers));

    for (int l = 0; l < layers; ++l) {
        auto k_f = randn_bf16(rng, static_cast<std::size_t>(total_acc) * k_qsa_d, 0.7);
        h_k_all[static_cast<std::size_t>(l)] = to_bf16(k_f);
        d_k_ref.emplace_back(h_k_all[static_cast<std::size_t>(l)]);
        d_k_stash.emplace_back(static_cast<std::size_t>(k_max_m) * k_qsa_d);
        d_norm_w.emplace_back(randn(rng, k_qsa_d, 0.25, 1.0));
        d_tail_ref.emplace_back(static_cast<std::size_t>(compress_ratio) * k_qsa_d);
        d_tail_def.emplace_back(static_cast<std::size_t>(compress_ratio) * k_qsa_d);
        d_pool_ref.emplace_back(static_cast<std::size_t>(max_blocks) * k_qsa_d);
        d_pool_def.emplace_back(static_cast<std::size_t>(max_blocks) * k_qsa_d);

        attn::QsaIndexAppend app{};
        app.k_raw = d_k_ref[static_cast<std::size_t>(l)].get();
        app.k_norm_weight = d_norm_w[static_cast<std::size_t>(l)].get();
        app.norm_eps = k_eps;
        app.rotary_dim = k_rotary;
        app.rope_theta = k_theta;
        app.head_dim = k_qsa_d;
        app.compress_ratio = compress_ratio;
        app.tokens = k_prefix;
        app.pos0 = 0;
        app.k_raw_tail = d_tail_ref[static_cast<std::size_t>(l)].get();
        app.k_pool_fp8 = d_pool_ref[static_cast<std::size_t>(l)].get();
        attn::qsa_index_append(app, gpu.stream.get());

        app.k_raw_tail = d_tail_def[static_cast<std::size_t>(l)].get();
        app.k_pool_fp8 = d_pool_def[static_cast<std::size_t>(l)].get();
        attn::qsa_index_append(app, gpu.stream.get());
    }

    int cur_pos = k_prefix;
    for (int acc : round_accepts) {
        for (int l = 0; l < layers; ++l) {
            std::vector<uint16_t> draft_rows(static_cast<std::size_t>(k_max_m) * k_qsa_d);
            const auto& full_k = h_k_all[static_cast<std::size_t>(l)];
            std::copy_n(full_k.data() + static_cast<std::size_t>(cur_pos) * k_qsa_d,
                        static_cast<std::size_t>(acc) * k_qsa_d, draft_rows.data());
            const auto junk = to_bf16(
                randn_bf16(rng, static_cast<std::size_t>(k_max_m - acc) * k_qsa_d, 3.0));
            std::copy_n(junk.data(), junk.size(),
                        draft_rows.data() + static_cast<std::size_t>(acc) * k_qsa_d);
            CUDA_CHECK(cudaMemcpyAsync(d_k_stash[static_cast<std::size_t>(l)].get(),
                                       draft_rows.data(), draft_rows.size() * sizeof(uint16_t),
                                       cudaMemcpyHostToDevice, gpu.stream.get()));

            for (int t = 0; t < acc; ++t) {
                attn::QsaIndexAppend ref_app{};
                ref_app.k_raw = d_k_ref[static_cast<std::size_t>(l)].get() +
                                static_cast<std::size_t>(cur_pos + t) * k_qsa_d;
                ref_app.k_norm_weight = d_norm_w[static_cast<std::size_t>(l)].get();
                ref_app.norm_eps = k_eps;
                ref_app.rotary_dim = k_rotary;
                ref_app.rope_theta = k_theta;
                ref_app.head_dim = k_qsa_d;
                ref_app.compress_ratio = compress_ratio;
                ref_app.tokens = 1;
                ref_app.pos0 = cur_pos + t;
                ref_app.k_raw_tail = d_tail_ref[static_cast<std::size_t>(l)].get();
                ref_app.k_pool_fp8 = d_pool_ref[static_cast<std::size_t>(l)].get();
                attn::qsa_index_append(ref_app, gpu.stream.get());
            }
        }

        attn::QsaIndexAppendBatch batch{};
        batch.layers = layers;
        batch.norm_eps = k_eps;
        batch.rotary_dim = k_rotary;
        batch.rope_theta = k_theta;
        batch.head_dim = k_qsa_d;
        batch.compress_ratio = compress_ratio;
        batch.tokens = acc;
        batch.pos0 = cur_pos;
        for (int l = 0; l < layers; ++l) {
            batch.k_raw[l] = d_k_stash[static_cast<std::size_t>(l)].get();
            batch.k_norm_weight[l] = d_norm_w[static_cast<std::size_t>(l)].get();
            batch.k_raw_tail[l] = d_tail_def[static_cast<std::size_t>(l)].get();
            batch.k_pool_fp8[l] = d_pool_def[static_cast<std::size_t>(l)].get();
        }
        attn::qsa_index_append_batch(batch, gpu.stream.get());
        cur_pos += acc;
    }
    gpu.sync();

    const int n_blocks = cur_pos / compress_ratio;
    const int tail_valid = cur_pos % compress_ratio;
    for (int l = 0; l < layers; ++l) {
        const auto p_ref = d_pool_ref[static_cast<std::size_t>(l)].download();
        const auto p_def = d_pool_def[static_cast<std::size_t>(l)].download();
        for (int i = 0; i < n_blocks * k_qsa_d; ++i) {
            SEPPIA_TEST_EQ(p_def[static_cast<std::size_t>(i)], p_ref[static_cast<std::size_t>(i)]);
        }
        const auto t_ref = d_tail_ref[static_cast<std::size_t>(l)].download();
        const auto t_def = d_tail_def[static_cast<std::size_t>(l)].download();
        for (int s = 0; s < tail_valid; ++s) {
            for (int d = 0; d < k_qsa_d; ++d) {
                const auto idx = static_cast<std::size_t>(s) * k_qsa_d + static_cast<std::size_t>(d);
                SEPPIA_TEST_EQ(t_def[idx], t_ref[idx]);
            }
        }
    }
    std::printf("  qsa_deferred_partial_accept r=%d layers=%d pos=%d: bit-exact PASS\n",
                compress_ratio, layers, cur_pos);
}

void test_gqa_compact_and_restore_seal(const GpuContext& gpu, kv::Format fmt, uint64_t seed) {
    Rng rng(seed);
    const attn::GqaShape shape{.q_heads = k_hq, .kv_heads = k_hkv, .head_dim = k_d};
    constexpr int k_p = kv::k_seal_sink_tokens;
    constexpr int k_ring = kv::k_seal_ring_tokens;
    constexpr int k_m = 8;

    for (int base_pos : {60, 124, 380}) {
        const int total = base_pos + k_m;
        const auto k_all = randn_bf16(rng, static_cast<std::size_t>(total) * k_hkv * k_d, 0.5);
        const auto v_all = randn_bf16(rng, static_cast<std::size_t>(total) * k_hkv * k_d, 0.5);
        const auto k_u16 = to_bf16(k_all);
        const auto v_u16 = to_bf16(v_all);
        DeviceArray<uint16_t> dk(k_u16);
        DeviceArray<uint16_t> dv(v_u16);

        PackedKv kv_buf(fmt, total + 16, k_hkv, k_d);
        kv_buf.pack_all(gpu, fmt, dk.get(), dv.get(), total, shape);
        gpu.sync();

        const auto pre_ks = kv_buf.seal->k_sink.download();
        const auto pre_vs = kv_buf.seal->v_sink.download();
        const auto pre_kw = kv_buf.seal->k_win.download();
        const auto pre_vw = kv_buf.seal->v_win.download();

        kernels::TreeCommit commit{};
        const std::vector<int16_t> src_slots = {0, 2, 5, 7};
        commit.count = static_cast<int32_t>(src_slots.size());
        for (std::size_t j = 0; j < src_slots.size(); ++j) commit.path[j] = src_slots[j];
        DeviceArray<kernels::TreeCommit> d_commit(std::vector<kernels::TreeCommit>{commit});
        DeviceArray<int64_t> d_base(std::vector<int64_t>{base_pos});

        attn::GqaCompactKv ck{};
        ck.format = fmt;
        ck.pos_dev = d_base.get();
        ck.layers = 1;
        ck.k_sink[0] = kv_buf.seal->k_sink.get();
        ck.v_sink[0] = kv_buf.seal->v_sink.get();
        ck.k_win[0] = kv_buf.seal->k_win.get();
        ck.v_win[0] = kv_buf.seal->v_win.get();
        ck.shape = shape;
        attn::gqa_compact_kv(ck, d_commit.get(), gpu.stream.get());
        gpu.sync();

        const auto got_ks = kv_buf.seal->k_sink.download();
        const auto got_vs = kv_buf.seal->v_sink.download();
        const auto got_kw = kv_buf.seal->k_win.download();
        const auto got_vw = kv_buf.seal->v_win.download();

        auto read_slot = [&](const std::vector<uint16_t>& sink, const std::vector<uint16_t>& win,
                             int pos, int g, int d) -> uint16_t {
            if (pos < k_p) {
                return sink[(static_cast<std::size_t>(g) * k_p + pos) * k_d + d];
            }
            const int rslot = (pos - k_p) & (k_ring - 1);
            return win[(static_cast<std::size_t>(g) * k_ring + rslot) * k_d + d];
        };

        for (int j = 0; j < static_cast<int>(src_slots.size()); ++j) {
            const int dst_p = base_pos + j;
            const int src_p = base_pos + src_slots[static_cast<std::size_t>(j)];
            for (int g = 0; g < k_hkv; ++g) {
                for (int d = 0; d < k_d; ++d) {
                    SEPPIA_TEST_EQ(read_slot(got_ks, got_kw, dst_p, g, d),
                                   read_slot(pre_ks, pre_kw, src_p, g, d));
                    SEPPIA_TEST_EQ(read_slot(got_vs, got_vw, dst_p, g, d),
                                   read_slot(pre_vs, pre_vw, src_p, g, d));
                }
            }
        }
    }

    const int pos0 = 420;
    const int n_wide = 24;
    const int keep = 7;
    const auto k_pre = to_bf16(randn_bf16(rng, static_cast<std::size_t>(pos0) * k_hkv * k_d, 0.5));
    const auto v_pre = to_bf16(randn_bf16(rng, static_cast<std::size_t>(pos0) * k_hkv * k_d, 0.5));
    const auto k_spec = to_bf16(randn_bf16(rng, static_cast<std::size_t>(n_wide) * k_hkv * k_d, 1.5));
    const auto v_spec = to_bf16(randn_bf16(rng, static_cast<std::size_t>(n_wide) * k_hkv * k_d, 1.5));

    DeviceArray<uint16_t> dk_pre(k_pre);
    DeviceArray<uint16_t> dv_pre(v_pre);
    DeviceArray<uint16_t> dk_spec(k_spec);
    DeviceArray<uint16_t> dv_spec(v_spec);

    PackedKv kv_buf(fmt, pos0 + n_wide + 16, k_hkv, k_d);
    kv_buf.pack_all(gpu, fmt, dk_pre.get(), dv_pre.get(), pos0, shape);
    gpu.sync();

    const auto kw_before = kv_buf.seal->k_win.download();
    const auto vw_before = kv_buf.seal->v_win.download();
    std::vector<uint16_t> bak_host;
    bak_host.reserve(kw_before.size() + vw_before.size());
    bak_host.insert(bak_host.end(), kw_before.begin(), kw_before.end());
    bak_host.insert(bak_host.end(), vw_before.begin(), vw_before.end());
    DeviceArray<uint16_t> d_bak(bak_host);

    attn::GqaPackKv pk{};
    pk.format = fmt;
    pk.k = dk_spec.get();
    pk.v = dv_spec.get();
    pk.tokens = n_wide;
    pk.pos0 = pos0;
    pk.shape = shape;
    kv_buf.bind(pk);
    attn::gqa_pack_kv(pk, gpu.stream.get());
    gpu.sync();
    const auto kw_mid = kv_buf.seal->k_win.download();
    const auto vw_mid = kv_buf.seal->v_win.download();

    attn::GqaRestoreSealWin rst{};
    rst.begin_pos = pos0 + keep;
    rst.end_pos = pos0 + n_wide;
    rst.layers = 1;
    rst.backup_base = d_bak.get();
    rst.k_win[0] = kv_buf.seal->k_win.get();
    rst.v_win[0] = kv_buf.seal->v_win.get();
    rst.shape = shape;
    attn::gqa_restore_seal_win(rst, gpu.stream.get());
    gpu.sync();

    const auto kw_after = kv_buf.seal->k_win.download();
    const auto vw_after = kv_buf.seal->v_win.download();

    for (int i = 0; i < n_wide; ++i) {
        const int pos = pos0 + i;
        const int rslot = (pos - k_p) & (k_ring - 1);
        for (int g = 0; g < k_hkv; ++g) {
            for (int d = 0; d < k_d; ++d) {
                const std::size_t woff = (static_cast<std::size_t>(g) * k_ring + rslot) * k_d + d;
                if (i < keep) {
                    SEPPIA_TEST_EQ(kw_after[woff], kw_mid[woff]);
                    SEPPIA_TEST_EQ(vw_after[woff], vw_mid[woff]);
                } else {
                    SEPPIA_TEST_EQ(kw_after[woff], kw_before[woff]);
                    SEPPIA_TEST_EQ(vw_after[woff], vw_before[woff]);
                }
            }
        }
    }
    std::printf("  gqa_compact_and_restore_%s: bit-exact PASS\n",
                std::string(kv::name_of(fmt)).c_str());
}

void test_gqa_pack_and_index_append_seal(const GpuContext& gpu, uint64_t seed) {
    Rng rng(seed);
    const attn::GqaShape shape{.q_heads = k_hq, .kv_heads = k_hkv, .head_dim = k_d};
    constexpr int k_rotary = 64;
    constexpr float k_theta = 10000000.0f;
    constexpr float k_eps = 1e-6f;
    const int pre_n = 300;
    const int step_n = 5;
    const int total = pre_n + step_n;
    const int max_blocks = (total + k_qsa_r - 1) / k_qsa_r;

    const auto k_all = to_bf16(randn_bf16(rng, static_cast<std::size_t>(total) * k_hkv * k_d, 0.5));
    const auto v_all = to_bf16(randn_bf16(rng, static_cast<std::size_t>(total) * k_hkv * k_d, 0.5));
    const auto k_idx = to_bf16(randn_bf16(rng, static_cast<std::size_t>(total) * k_qsa_d, 0.7));
    const auto norm_w = randn(rng, k_qsa_d, 0.25, 1.0);

    DeviceArray<uint16_t> dk(k_all);
    DeviceArray<uint16_t> dv(v_all);
    DeviceArray<uint16_t> dk_idx(k_idx);
    DeviceArray<float> d_nw(norm_w);

    PackedKv kv_ref(kv::Format::seal2, total + 16, k_hkv, k_d);
    PackedKv kv_fused(kv::Format::seal2, total + 16, k_hkv, k_d);
    kv_ref.pack_all(gpu, kv::Format::seal2, dk.get(), dv.get(), pre_n, shape);
    kv_fused.pack_all(gpu, kv::Format::seal2, dk.get(), dv.get(), pre_n, shape);

    DeviceArray<float> d_tail_ref(static_cast<std::size_t>(k_qsa_r) * k_qsa_d);
    DeviceArray<float> d_tail_fused(static_cast<std::size_t>(k_qsa_r) * k_qsa_d);
    DeviceArray<uint8_t> d_pool_ref(static_cast<std::size_t>(max_blocks) * k_qsa_d);
    DeviceArray<uint8_t> d_pool_fused(static_cast<std::size_t>(max_blocks) * k_qsa_d);

    attn::QsaIndexAppend init_app{};
    init_app.k_raw = dk_idx.get();
    init_app.k_norm_weight = d_nw.get();
    init_app.norm_eps = k_eps;
    init_app.rotary_dim = k_rotary;
    init_app.rope_theta = k_theta;
    init_app.head_dim = k_qsa_d;
    init_app.compress_ratio = k_qsa_r;
    init_app.tokens = pre_n;
    init_app.pos0 = 0;
    init_app.k_raw_tail = d_tail_ref.get();
    init_app.k_pool_fp8 = d_pool_ref.get();
    attn::qsa_index_append(init_app, gpu.stream.get());
    init_app.k_raw_tail = d_tail_fused.get();
    init_app.k_pool_fp8 = d_pool_fused.get();
    attn::qsa_index_append(init_app, gpu.stream.get());

    DeviceArray<int64_t> d_pos(std::vector<int64_t>{pre_n});

    attn::GqaPackKv pk{};
    pk.format = kv::Format::seal2;
    pk.k = dk.get() + static_cast<std::size_t>(pre_n) * k_hkv * k_d;
    pk.v = dv.get() + static_cast<std::size_t>(pre_n) * k_hkv * k_d;
    pk.tokens = step_n;
    pk.pos_dev = d_pos.get();
    pk.shape = shape;
    kv_ref.bind(pk);
    attn::gqa_pack_kv(pk, gpu.stream.get());

    attn::QsaIndexAppend app{};
    app.k_raw = dk_idx.get() + static_cast<std::size_t>(pre_n) * k_qsa_d;
    app.k_norm_weight = d_nw.get();
    app.norm_eps = k_eps;
    app.rotary_dim = k_rotary;
    app.rope_theta = k_theta;
    app.head_dim = k_qsa_d;
    app.compress_ratio = k_qsa_r;
    app.tokens = step_n;
    app.pos_dev = d_pos.get();
    app.k_raw_tail = d_tail_ref.get();
    app.k_pool_fp8 = d_pool_ref.get();
    attn::qsa_index_append(app, gpu.stream.get());

    attn::GqaPackKv pk_fused = pk;
    kv_fused.bind(pk_fused);
    attn::QsaIndexAppend app_fused = app;
    app_fused.k_raw_tail = d_tail_fused.get();
    app_fused.k_pool_fp8 = d_pool_fused.get();
    attn::gqa_pack_and_index_append(pk_fused, app_fused, gpu.stream.get());
    gpu.sync();

    SEPPIA_TEST_CHECK(kv_fused.seal->k_sink.download() == kv_ref.seal->k_sink.download());
    SEPPIA_TEST_CHECK(kv_fused.seal->v_sink.download() == kv_ref.seal->v_sink.download());
    SEPPIA_TEST_CHECK(kv_fused.seal->k_win.download() == kv_ref.seal->k_win.download());
    SEPPIA_TEST_CHECK(kv_fused.seal->v_win.download() == kv_ref.seal->v_win.download());
    SEPPIA_TEST_CHECK(d_pool_fused.download() == d_pool_ref.download());
    SEPPIA_TEST_CHECK(d_tail_fused.download() == d_tail_ref.download());
    std::printf("  gqa_pack_and_index_append_seal2: bit-exact PASS\n");
}

void test_gqa_decode_188sm_and_pdl(const GpuContext& gpu, uint64_t seed) {
    Rng rng(seed);
    const attn::GqaShape shape{.q_heads = k_hq, .kv_heads = k_hkv, .head_dim = k_d};
    const int total_ctx = 2048;
    const auto k_all = randn_bf16(rng, static_cast<std::size_t>(total_ctx) * k_hkv * k_d, 0.5);
    const auto v_all = randn_bf16(rng, static_cast<std::size_t>(total_ctx) * k_hkv * k_d, 0.5);
    DeviceArray<uint16_t> dk(to_bf16(k_all));
    DeviceArray<uint16_t> dv(to_bf16(v_all));

    PackedKv kv_buf(kv::Format::seal2, total_ctx, k_hkv, k_d);
    kv_buf.pack_all(gpu, kv::Format::seal2, dk.get(), dv.get(), total_ctx, shape);

    for (int m_dec : {1, 8}) {
        const auto q = randn_bf16(rng, static_cast<std::size_t>(m_dec) * k_hq * k_d, 0.5);
        DeviceArray<uint16_t> dq(to_bf16(q));
        const std::size_t scratch_b = attn::gqa_decode_scratch_bytes(m_dec, shape);
        DeviceArray<uint8_t> d_scratch(scratch_b);
        DeviceArray<uint16_t> d_out_ref(static_cast<std::size_t>(m_dec) * k_hq * k_d);
        DeviceArray<uint16_t> d_out_188(static_cast<std::size_t>(m_dec) * k_hq * k_d);

        attn::GqaDecode dec{};
        dec.q = dq.get();
        dec.m = m_dec;
        dec.format = kv::Format::seal2;
        kv_buf.bind(dec);
        dec.pos0 = total_ctx - m_dec;
        dec.max_ctx_tokens = total_ctx;
        dec.scratch = d_scratch.get();
        dec.scratch_bytes = scratch_b;
        dec.out = d_out_ref.get();
        dec.shape = shape;
        dec.sms = 0;
        dec.use_pdl = false;
        attn::gqa_decode(dec, gpu.stream.get());

        dec.out = d_out_188.get();
        dec.sms = 188;
        dec.use_pdl = true;
        attn::gqa_decode(dec, gpu.stream.get());
        gpu.sync();

        const auto got_ref = bf16_download(d_out_ref);
        const auto got_188 = bf16_download(d_out_188);
        std::vector<double> ref_d(got_ref.begin(), got_ref.end());
        const double rel = rel_l2(got_188, ref_d);
        const double cos = cosine(got_188, ref_d);
        SEPPIA_TEST_CHECK(rel < 1e-2);
        SEPPIA_TEST_CHECK(cos > 0.9999);
        std::printf("  gqa_decode_188sm_pdl_seal2 ctx=%d m=%d: rel=%.6f cos=%.6f PASS\n",
                    total_ctx, m_dec, rel, cos);
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (skip_without_gpu()) return 0;
    GpuContext gpu;

    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
        run_benchmarks(gpu);
        return 0;
    }

    std::printf("L0 kernels_gqa_qsa (head_dim=%d q=%d kv=%d)\n", k_d, k_hq, k_hkv);

    struct DenseCase { kv::Format fmt; int ctx; int m; bool gate; bool interleaved; bool pos_dev; uint64_t seed; };
    constexpr DenseCase k_dense_cases[] = {
        {kv::Format::bf16, 192, 1, false, false, false, 101},
        {kv::Format::bf16, 1050, 1, true, false, false, 111},
        {kv::Format::bf16, 517, 8, true, true, true, 102},
        {kv::Format::fp8, 517, 1, true, false, false, 103},
        {kv::Format::fp8, 517, 8, true, true, true, 104},
        {kv::Format::seal2, 540, 1, true, false, false, 105},
        {kv::Format::seal2, 540, 8, true, true, true, 106},
        {kv::Format::seal3, 540, 1, false, false, false, 107},
        {kv::Format::seal3, 540, 8, true, true, true, 108},
        {kv::Format::seal4, 540, 7, true, true, true, 109},
        {kv::Format::seal42, 540, 8, true, true, false, 110},
    };
    for (const auto& c : k_dense_cases) {
        test_gqa_dense_format(gpu, c.fmt, c.ctx, c.m, c.gate, c.interleaved, c.pos_dev, c.seed);
    }

    struct SparseDecodeCase { kv::Format fmt; int m; int ctx; int budget; uint64_t seed; };
    constexpr SparseDecodeCase k_sparse_decode_cases[] = {
        {kv::Format::bf16, 1, 145, 256, 200},
        {kv::Format::bf16, 8, 613, 256, 201},
        {kv::Format::fp8, 1, 613, 256, 202},
        {kv::Format::seal2, 8, 613, 256, 203},
        {kv::Format::seal3, 1, 613, 256, 204},
        {kv::Format::seal4, 7, 613, 256, 206},
    };
    for (const auto& c : k_sparse_decode_cases) {
        test_qsa_indexer_and_sparse_decode(gpu, c.fmt, c.m, c.ctx, c.budget, c.seed);
    }

    struct GridStrideCase { int m; int n_blocks; int budget; uint64_t seed; };
    constexpr GridStrideCase k_grid_cases[] = {
        {1, 6144, 256, 250},
        {7, 17000, 256, 251},
        {8, 17000, 256, 252},
    };
    for (const auto& c : k_grid_cases) {
        test_qsa_persistent_grid_stride(gpu, c.m, c.n_blocks, c.budget, c.seed);
    }

    test_qsa_fused_topk_exact(gpu, "multi_cta", 4, 20000, 512, 0, 260);
    test_qsa_fused_topk_exact(gpu, "radix_fallback_single", 2, 5000, 512, 1, 261);
    test_qsa_fused_topk_exact(gpu, "radix_fallback_multi", 4, 20000, 512, 1, 262);
    test_qsa_fused_topk_exact(gpu, "cand_eq_ties", 4, 20000, 512, 2, 263);
    // Prefill-shaped launches (hundreds of rows, one CTA per row) through the radix fallback:
    // the caller branches on meta[2] right before radix_select_slice_512 rewrites meta[], so a
    // missing barrier there let slow warps take the wrong path and push n_gt past k (OOB write).
    test_qsa_fused_topk_exact(gpu, "radix_fallback_prefill_rows", 512, 20000, 512, 1, 264);
    test_qsa_fused_topk_exact(gpu, "cand_eq_ties_prefill_rows", 512, 20000, 512, 2, 265);
    test_qsa_fused_topk_exact(gpu, "all_zero_multi_cta", 8, 20000, 512, 3, 266);
    test_qsa_fused_topk_exact(gpu, "small_300_unsorted", 4, 300, 512, 0, 275, false);
    test_qsa_fused_topk_exact(gpu, "small_594_sorted", 8, 594, 512, 0, 267, true);
    test_qsa_fused_topk_exact(gpu, "small_594_unsorted", 8, 594, 512, 0, 268, false);
    test_qsa_fused_topk_exact(gpu, "small_594_ties_sorted", 64, 594, 512, 1, 269, true);
    test_qsa_fused_topk_exact(gpu, "small_594_ties_unsorted", 64, 594, 512, 2, 270, false);
    test_qsa_fused_topk_exact(gpu, "small_2048_ties_unsorted", 16, 2048, 512, 2, 271, false);
    test_qsa_fused_topk_exact(gpu, "small_594_all_zero", 8, 594, 512, 3, 272, false);
    test_qsa_fused_topk_exact(gpu, "large_5000_asc_ids", 4, 5000, 512, 0, 273, false);
    test_qsa_fused_topk_exact(gpu, "multi_20000_asc_ids", 4, 20000, 512, 0, 274, false);

    struct SparsePrefillCase { kv::Format fmt; int ctx; int pos0; int budget; bool gate; uint64_t seed; };
    constexpr SparsePrefillCase k_sparse_prefill_cases[] = {
        {kv::Format::bf16, 333, 0, 256, true, 301},
        {kv::Format::bf16, 405, 368, 256, false, 302},
        {kv::Format::fp8, 333, 0, 256, true, 303},
        {kv::Format::seal2, 333, 0, 256, true, 304},
        {kv::Format::seal3, 405, 368, 256, true, 305},
    };
    for (const auto& c : k_sparse_prefill_cases) {
        test_qsa_tc_and_sparse_prefill(gpu, c.fmt, c.ctx, c.pos0, c.budget, c.gate, c.seed);
    }

    test_gqa_seal_chunked_and_multiturn(gpu, kv::Format::seal2, 401);
    test_gqa_seal_chunked_and_multiturn(gpu, kv::Format::seal3, 402);
    test_gqa_seal_step_multilayer(gpu, kv::Format::seal2, 17, 420);
    test_gqa_seal_step_multilayer(gpu, kv::Format::seal42, 17, 421);

    struct ShortCtxCase { kv::Format fmt; int ctx; int m; bool pos_dev; uint64_t seed; };
    constexpr ShortCtxCase k_short_cases[] = {
        {kv::Format::seal2, 64, 1, true, 403},
        {kv::Format::seal2, 128, 8, true, 404},
        {kv::Format::seal2, 256, 8, false, 405},
        {kv::Format::bf16, 128, 8, true, 406},
        {kv::Format::bf16, 16, 1, false, 407},
        {kv::Format::bf16, 17, 2, true, 408},
        {kv::Format::fp8, 46, 1, true, 409},
        {kv::Format::fp8, 256, 1, true, 410},
        {kv::Format::fp8, 257, 1, true, 411},
        {kv::Format::fp8, 46, 8, true, 412},
        {kv::Format::fp8, 256, 8, true, 413},
        {kv::Format::fp8, 257, 8, true, 414},
    };
    for (const auto& c : k_short_cases) {
        test_gqa_short_ctx_decode(gpu, c.fmt, c.ctx, c.m, c.pos_dev, c.seed);
    }

    test_qsa_deferred_partial_accept(gpu, 2, 4, 430);
    test_qsa_deferred_partial_accept(gpu, 4, 4, 431);
    test_gqa_compact_and_restore_seal(gpu, kv::Format::seal2, 440);
    test_gqa_compact_and_restore_seal(gpu, kv::Format::seal42, 441);
    test_gqa_pack_and_index_append_seal(gpu, 442);
    test_gqa_decode_188sm_and_pdl(gpu, 443);

    std::printf("PASS: kernels_gqa_qsa\n");
    return 0;
}
