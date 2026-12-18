#include "core/convert.h"
#include "core/memory.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/common/slot_input.h"
#include "kernels/common/tree_spec.h"
#include "kernels/gdn/gdn.h"
#include "l0_common.h"
#include "models/nemochonk/kernels.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;
namespace knc = seppia::models::nemochonk::kernels_nc;

template <class T>
cuda::DeviceBuffer upload(const std::vector<T>& v) {
    cuda::DeviceBuffer buf(v.size() * sizeof(T));
    if (!v.empty()) CUDA_CHECK(cudaMemcpy(buf.data(), v.data(), buf.bytes(), cudaMemcpyHostToDevice));
    return buf;
}

template <class T>
std::vector<T> download(const cuda::DeviceBuffer& buf, std::size_t count) {
    std::vector<T> out(count);
    if (count > 0) CUDA_CHECK(cudaMemcpy(out.data(), buf.data(), count * sizeof(T), cudaMemcpyDeviceToHost));
    return out;
}

std::vector<uint16_t> to_bf16_vec(const std::vector<float>& src) {
    std::vector<uint16_t> out(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) out[i] = seppia::f32_to_bf16(src[i]);
    return out;
}

std::vector<float> from_bf16_vec(const std::vector<uint16_t>& src) {
    std::vector<float> out(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) out[i] = seppia::bf16_to_f32(src[i]);
    return out;
}

float softplus_f(float x) noexcept {
    if (x > 20.0f) return x;
    if (x < -20.0f) return std::exp(x);
    return std::log1p(std::exp(x));
}

float sigmoid_f(float x) noexcept { return 1.0f / (1.0f + std::exp(-x)); }

void test_wide_residual_kernels(bool fast_mode, Stream stream) {
    Rng rng(101);
    const std::vector<int> dims = fast_mode ? std::vector<int>{256, 6656}
                                            : std::vector<int>{256, 3072, 6656};
    for (int dim : dims) {
        const int tokens = 3;
        std::vector<float> emb_f(static_cast<std::size_t>(tokens) * dim);
        std::vector<float> upd_f(static_cast<std::size_t>(tokens) * dim);
        std::vector<float> ext_f(static_cast<std::size_t>(tokens) * dim);
        std::vector<float> norm_w(static_cast<std::size_t>(dim));
        std::vector<float> steer_f(static_cast<std::size_t>(dim));
        for (float& v : emb_f) v = static_cast<float>(0.5 * rng.normal());
        for (float& v : upd_f) v = static_cast<float>(0.2 * rng.normal());
        for (float& v : ext_f) v = static_cast<float>(0.2 * rng.normal());
        for (float& v : norm_w) v = 0.8f + static_cast<float>(0.2 * rng.normal());
        for (float& v : steer_f) v = static_cast<float>(0.1 * rng.normal());

        const auto emb_b = to_bf16_vec(emb_f);
        const auto upd_b = to_bf16_vec(upd_f);
        const auto ext_b = to_bf16_vec(ext_f);
        const std::array<float, 3> read_w{0.4f, 0.35f, 0.25f};
        const std::array<float, 3> mix_w{0.92f, 0.95f, 0.98f};
        const std::array<float, 3> write_w{0.7f, 1.1f, 0.5f};

        auto d_emb = upload(emb_b);
        auto d_upd = upload(upd_b);
        auto d_ext = upload(ext_b);
        auto d_nw = upload(norm_w);
        auto d_st = upload(steer_f);
        auto d_rw = upload(std::vector<float>(read_w.begin(), read_w.end()));
        auto d_mw = upload(std::vector<float>(mix_w.begin(), mix_w.end()));
        auto d_ww = upload(std::vector<float>(write_w.begin(), write_w.end()));
        cuda::DeviceBuffer d_streams(static_cast<std::size_t>(tokens) * 3u * dim * sizeof(float));
        cuda::DeviceBuffer d_out(static_cast<std::size_t>(tokens) * dim * sizeof(uint16_t));

        knc::wide_res_init(d_emb.data(), static_cast<float*>(d_streams.data()), tokens, dim,
                           stream);
        knc::wide_res_write_mix(static_cast<float*>(d_streams.data()),
                                static_cast<const float*>(d_mw.data()),
                                static_cast<const float*>(d_ww.data()), d_upd.data(), d_ext.data(),
                                tokens, dim, stream, static_cast<const float*>(d_st.data()));
        knc::wide_res_read_norm(static_cast<const float*>(d_streams.data()),
                                static_cast<const float*>(d_rw.data()),
                                static_cast<const float*>(d_nw.data()), d_out.data(), tokens, dim,
                                1e-5f, stream);
        CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));

        const auto got_streams =
            download<float>(d_streams, static_cast<std::size_t>(tokens) * 3u * dim);
        const auto got_out =
            from_bf16_vec(download<uint16_t>(d_out, static_cast<std::size_t>(tokens) * dim));

        const auto emb_q = from_bf16_vec(emb_b);
        const auto upd_q = from_bf16_vec(upd_b);
        const auto ext_q = from_bf16_vec(ext_b);

        for (int t = 0; t < tokens; ++t) {
            std::vector<double> agg(static_cast<std::size_t>(dim), 0.0);
            double ss = 0.0;
            for (int c = 0; c < dim; ++c) {
                const std::size_t idx = static_cast<std::size_t>(t) * dim + c;
                const double u = static_cast<double>(upd_q[idx]) + static_cast<double>(ext_q[idx]) +
                                 static_cast<double>(steer_f[static_cast<std::size_t>(c)]);
                double a = 0.0;
                for (int s = 0; s < 3; ++s) {
                    const double st_val =
                        mix_w[static_cast<std::size_t>(s)] * emb_q[idx] +
                        write_w[static_cast<std::size_t>(s)] * u;
                    const std::size_t soff =
                        (static_cast<std::size_t>(t) * 3u + static_cast<std::size_t>(s)) * dim + c;
                    SEPPIA_TEST_NEAR(got_streams[soff], static_cast<float>(st_val), 1e-4f);
                    a += read_w[static_cast<std::size_t>(s)] * st_val;
                }
                agg[static_cast<std::size_t>(c)] = a;
                ss += a * a;
            }
            const double inv_rms = 1.0 / std::sqrt(ss / static_cast<double>(dim) + 1e-5);
            for (int c = 0; c < dim; ++c) {
                const float ref = static_cast<float>(
                    agg[static_cast<std::size_t>(c)] * inv_rms *
                    norm_w[static_cast<std::size_t>(c)]);
                SEPPIA_TEST_NEAR(got_out[static_cast<std::size_t>(t) * dim + c], ref, 3e-2f);
            }
        }
    }
}

void test_gdp_decode_prefill_and_commit(bool fast_mode, Stream stream) {
    Rng rng(202);
    const knc::GdpShape sh{
        .heads = fast_mode ? 2 : 4,
        .qk_dim = 128,
        .v_dim = 64,
        .num_updates = 3,
        .conv_k = 4,
        .rms_eps = 1e-5f,
        .decay_min = 0.0f,
    };
    const int tokens = fast_mode ? 10 : 18;
    const int ch = sh.channels();
    const int out_dim = sh.out_dim();

    std::vector<float> qkv_f(static_cast<std::size_t>(tokens) * ch);
    std::vector<float> a_f(static_cast<std::size_t>(tokens) * sh.heads);
    std::vector<float> b_f(static_cast<std::size_t>(tokens) * sh.num_updates * sh.heads);
    std::vector<float> neg_exp_a(static_cast<std::size_t>(sh.heads));
    std::vector<float> dt_bias(static_cast<std::size_t>(sh.heads));
    std::vector<float> init_state(static_cast<std::size_t>(sh.heads) * sh.v_dim * sh.qk_dim);

    for (float& v : qkv_f) v = static_cast<float>(0.3 * rng.normal());
    for (float& v : a_f) v = static_cast<float>(0.5 * rng.normal());
    for (float& v : b_f) v = static_cast<float>(0.5 * rng.normal());
    for (float& v : neg_exp_a) v = -0.3f - std::fabs(static_cast<float>(0.2 * rng.normal()));
    for (float& v : dt_bias) v = static_cast<float>(0.2 * rng.normal());
    for (float& v : init_state) v = static_cast<float>(0.1 * rng.normal());

    const auto qkv_b = to_bf16_vec(qkv_f);
    const auto a_b = to_bf16_vec(a_f);
    const auto b_b = to_bf16_vec(b_f);

    auto d_qkv = upload(qkv_b);
    auto d_a = upload(a_b);
    auto d_b = upload(b_b);
    auto d_neg_a = upload(neg_exp_a);
    auto d_dt = upload(dt_bias);

    auto d_st_dec = upload(init_state);
    auto d_st_wy = upload(init_state);
    cuda::DeviceBuffer d_out_dec(static_cast<std::size_t>(tokens) * out_dim * sizeof(uint16_t));
    cuda::DeviceBuffer d_out_wy(static_cast<std::size_t>(tokens) * out_dim * sizeof(uint16_t));

    knc::gdp_decode(d_qkv.data(), d_a.data(), d_b.data(),
                    static_cast<const float*>(d_neg_a.data()),
                    static_cast<const float*>(d_dt.data()), static_cast<float*>(d_st_dec.data()),
                    d_out_dec.data(), tokens, sh, true, nullptr, stream);
    knc::gdp_prefill_wy(d_qkv.data(), d_a.data(), d_b.data(),
                        static_cast<const float*>(d_neg_a.data()),
                        static_cast<const float*>(d_dt.data()), static_cast<float*>(d_st_wy.data()),
                        d_out_wy.data(), tokens, sh, stream);
    CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));

    const auto out_dec =
        from_bf16_vec(download<uint16_t>(d_out_dec, static_cast<std::size_t>(tokens) * out_dim));
    const auto out_wy =
        from_bf16_vec(download<uint16_t>(d_out_wy, static_cast<std::size_t>(tokens) * out_dim));
    const auto st_dec = download<float>(d_st_dec, init_state.size());
    const auto st_wy = download<float>(d_st_wy, init_state.size());

    double max_o_diff = 0.0;
    for (std::size_t i = 0; i < out_dec.size(); ++i) {
        max_o_diff = std::max(max_o_diff, static_cast<double>(std::fabs(out_dec[i] - out_wy[i])));
    }
    double max_s_diff = 0.0;
    for (std::size_t i = 0; i < st_dec.size(); ++i) {
        max_s_diff = std::max(max_s_diff, static_cast<double>(std::fabs(st_dec[i] - st_wy[i])));
    }
    SEPPIA_TEST_CHECK(max_o_diff < 5e-2);
    SEPPIA_TEST_CHECK(max_s_diff < 2e-2);

    const int accept_n = 3;
    auto d_st_ref = upload(init_state);
    auto d_st_def = upload(init_state);
    knc::gdp_decode(d_qkv.data(), d_a.data(), d_b.data(),
                    static_cast<const float*>(d_neg_a.data()),
                    static_cast<const float*>(d_dt.data()), static_cast<float*>(d_st_ref.data()),
                    d_out_dec.data(), accept_n, sh, true, nullptr, stream);
    knc::gdp_decode(d_qkv.data(), d_a.data(), d_b.data(),
                    static_cast<const float*>(d_neg_a.data()),
                    static_cast<const float*>(d_dt.data()), static_cast<float*>(d_st_def.data()),
                    d_out_wy.data(), 5, sh, false, nullptr, stream);
    kernels::TreeCommit tc{};
    tc.count = accept_n;
    for (int i = 0; i < accept_n; ++i) tc.path[i] = static_cast<int16_t>(i);
    auto d_tc = upload(std::vector<kernels::TreeCommit>{tc});
    knc::GdpCommitLayerDesc desc{
        .a_stash = d_a.data(),
        .b_stash = d_b.data(),
        .conv_in_stash = d_qkv.data(),
        .conv_w = nullptr,
        .neg_exp_a = static_cast<const float*>(d_neg_a.data()),
        .dt_bias = static_cast<const float*>(d_dt.data()),
        .conv_state = nullptr,
        .rec_state = static_cast<float*>(d_st_def.data()),
        .a_stride = sh.heads,
        .b_stride = sh.num_updates * sh.heads,
    };
    auto d_desc = upload(std::vector<knc::GdpCommitLayerDesc>{desc});
    knc::gdp_commit_all_layers(static_cast<const knc::GdpCommitLayerDesc*>(d_desc.data()), 1,
                               static_cast<const kernels::TreeCommit*>(d_tc.data()), sh, stream);
    CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
    const auto st_ref = download<float>(d_st_ref, init_state.size());
    const auto st_def = download<float>(d_st_def, init_state.size());
    for (std::size_t i = 0; i < st_ref.size(); ++i) {
        SEPPIA_TEST_NEAR(st_def[i], st_ref[i], 1e-4f);
    }

    const int conv_slots = sh.conv_k - 1;
    std::vector<float> conv_w(static_cast<std::size_t>(ch) * sh.conv_k);
    std::vector<float> init_conv(static_cast<std::size_t>(conv_slots) * ch);
    for (float& v : conv_w) v = static_cast<float>(0.25 * rng.normal());
    for (float& v : init_conv) v = static_cast<float>(0.3 * rng.normal());
    auto d_cw = upload(conv_w);
    auto d_conv_ref = upload(init_conv);
    auto d_conv_def = upload(init_conv);
    auto d_st_conv_ref = upload(init_state);
    auto d_st_conv_def = upload(init_state);
    cuda::DeviceBuffer d_qkv_conv(static_cast<std::size_t>(accept_n) * ch * sizeof(uint16_t));
    kernels::gdn::conv1d_silu(static_cast<const __nv_bfloat16*>(d_qkv.data()),
                              static_cast<const float*>(d_cw.data()),
                              static_cast<const float*>(d_conv_ref.data()),
                              static_cast<float*>(d_conv_ref.data()),
                              static_cast<__nv_bfloat16*>(d_qkv_conv.data()), accept_n, ch,
                              sh.conv_k, static_cast<cudaStream_t>(stream));
    knc::gdp_decode(d_qkv_conv.data(), d_a.data(), d_b.data(),
                    static_cast<const float*>(d_neg_a.data()),
                    static_cast<const float*>(d_dt.data()),
                    static_cast<float*>(d_st_conv_ref.data()), d_out_wy.data(), accept_n, sh, true,
                    nullptr, stream);
    knc::GdpCommitLayerDesc desc_conv{
        .a_stash = d_a.data(),
        .b_stash = d_b.data(),
        .conv_in_stash = d_qkv.data(),
        .conv_w = static_cast<const float*>(d_cw.data()),
        .neg_exp_a = static_cast<const float*>(d_neg_a.data()),
        .dt_bias = static_cast<const float*>(d_dt.data()),
        .conv_state = static_cast<float*>(d_conv_def.data()),
        .rec_state = static_cast<float*>(d_st_conv_def.data()),
        .a_stride = sh.heads,
        .b_stride = sh.num_updates * sh.heads,
    };
    auto d_desc_conv = upload(std::vector<knc::GdpCommitLayerDesc>{desc_conv});
    knc::gdp_commit_all_layers(static_cast<const knc::GdpCommitLayerDesc*>(d_desc_conv.data()), 1,
                               static_cast<const kernels::TreeCommit*>(d_tc.data()), sh, stream);
    CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
    const auto st_conv_ref = download<float>(d_st_conv_ref, init_state.size());
    const auto st_conv_def = download<float>(d_st_conv_def, init_state.size());
    const auto conv_ref = download<float>(d_conv_ref, init_conv.size());
    const auto conv_def = download<float>(d_conv_def, init_conv.size());
    for (std::size_t i = 0; i < st_conv_ref.size(); ++i) {
        SEPPIA_TEST_NEAR(st_conv_def[i], st_conv_ref[i], 2e-3f);
    }
    for (std::size_t i = 0; i < conv_ref.size(); ++i) {
        SEPPIA_TEST_NEAR(conv_def[i], conv_ref[i], 1e-4f);
    }

    std::vector<float> z_f(static_cast<std::size_t>(tokens) * out_dim);
    std::vector<float> nw_f(static_cast<std::size_t>(out_dim));
    for (float& v : z_f) v = static_cast<float>(0.5 * rng.normal());
    for (float& v : nw_f) v = 0.9f + static_cast<float>(0.1 * rng.normal());
    const auto z_b = to_bf16_vec(z_f);
    auto d_z = upload(z_b);
    auto d_nw = upload(nw_f);
    cuda::DeviceBuffer d_gated(static_cast<std::size_t>(tokens) * out_dim * sizeof(uint16_t));
    knc::gdp_mamba2_norm_gate(d_out_dec.data(), d_z.data(), static_cast<const float*>(d_nw.data()),
                              d_gated.data(), tokens, sh.heads, sh.v_dim, 1e-5f, stream);
    CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
    const auto got_g =
        from_bf16_vec(download<uint16_t>(d_gated, static_cast<std::size_t>(tokens) * out_dim));
    const auto z_q = from_bf16_vec(z_b);
    for (int t = 0; t < tokens; ++t) {
        for (int h = 0; h < sh.heads; ++h) {
            const std::size_t hbase = (static_cast<std::size_t>(t) * sh.heads + h) * sh.v_dim;
            const std::size_t wbase = static_cast<std::size_t>(h) * sh.v_dim;
            double ss = 0.0;
            for (int c = 0; c < sh.v_dim; ++c) {
                const float zv = z_q[hbase + c];
                const double g = out_dec[hbase + c] *
                                 (static_cast<double>(zv) * sigmoid_f(zv));
                ss += g * g;
            }
            const double inv_rms = 1.0 / std::sqrt(ss / static_cast<double>(sh.v_dim) + 1e-5);
            for (int c = 0; c < sh.v_dim; ++c) {
                const std::size_t idx = hbase + c;
                const float zv = z_q[idx];
                const double g = out_dec[idx] * (static_cast<double>(zv) * sigmoid_f(zv));
                const float ref = static_cast<float>(g * inv_rms * nw_f[wbase + c]);
                SEPPIA_TEST_NEAR(got_g[idx], ref, 3e-2f);
            }
        }
    }

    (void)softplus_f(0.0f);
}

void test_aux_kernels(Stream stream) {
    const int rows = 3;
    const int dim = 16;
    std::vector<uint16_t> a(static_cast<std::size_t>(rows) * dim);
    std::vector<uint16_t> b(static_cast<std::size_t>(rows) * dim);
    for (std::size_t i = 0; i < a.size(); ++i) {
        a[i] = seppia::f32_to_bf16(static_cast<float>(i));
        b[i] = seppia::f32_to_bf16(static_cast<float>(100 + i));
    }
    auto d_a = upload(a);
    auto d_b = upload(b);
    cuda::DeviceBuffer d_cat(static_cast<std::size_t>(rows) * 2u * dim * sizeof(uint16_t));
    knc::concat_bf16_rows(d_a.data(), d_b.data(), d_cat.data(), rows, dim, stream);
    CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
    const auto got_cat = download<uint16_t>(d_cat, static_cast<std::size_t>(rows) * 2u * dim);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < dim; ++c) {
            SEPPIA_TEST_EQ(got_cat[static_cast<std::size_t>(r) * 2u * dim + c],
                           a[static_cast<std::size_t>(r) * dim + c]);
            SEPPIA_TEST_EQ(got_cat[static_cast<std::size_t>(r) * 2u * dim + dim + c],
                           b[static_cast<std::size_t>(r) * dim + c]);
        }
    }

    std::vector<float> logits{-10.0f, -1.0f, 0.0f, 2.5f, 50.0f};
    auto d_log = upload(logits);
    knc::apply_logit_softcap_f32(static_cast<float*>(d_log.data()), logits.size(), 30.0f, stream);
    CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
    const auto got_log = download<float>(d_log, logits.size());
    for (std::size_t i = 0; i < logits.size(); ++i) {
        SEPPIA_TEST_NEAR(got_log[i], 30.0f * std::tanh(logits[i] / 30.0f), 1e-5f);
    }
}

void test_nemochonk_dsa_indexer_2048(GpuContext& gpu, uint64_t seed) {
    namespace attn = seppia::kernels::attn;
    constexpr int k_qsa_d = attn::k_qsa_head_dim;
    Rng rng(seed);
    constexpr int k_n = 2560;
    constexpr int k_m = 2;
    constexpr int k_qh = 4;
    constexpr int k_budget = 2048;
    constexpr float k_eps = 1e-5f;
    const float score_scale = 1.0f / std::sqrt(512.0f);

    const auto k_raw = randn_bf16(rng, static_cast<std::size_t>(k_n) * k_qsa_d, 0.7);
    const auto k_nw = randn(rng, k_qsa_d, 0.25, 1.0);
    const auto k_nb = randn(rng, k_qsa_d, 0.25, 0.0);
    const auto q_idx = randn_bf16(rng, static_cast<std::size_t>(k_m) * k_qh * k_qsa_d, 0.6);
    const auto q_w = randn_bf16(rng, static_cast<std::size_t>(k_m) * k_qh, 0.5);

    DeviceArray<uint16_t> d_k(to_bf16(k_raw)), d_q(to_bf16(q_idx)), d_qw(to_bf16(q_w));
    DeviceArray<float> d_nw(k_nw), d_nb(k_nb);
    DeviceArray<uint8_t> d_pool(static_cast<std::size_t>(k_n) * k_qsa_d);
    DeviceArray<uint8_t> d_pool_batch(static_cast<std::size_t>(k_n) * k_qsa_d);

    attn::QsaIndexAppend app{};
    app.k_raw = d_k.get();
    app.k_norm_weight = d_nw.get();
    app.k_norm_bias = d_nb.get();
    app.norm_eps = k_eps;
    app.rotary_dim = 0;
    app.rope_theta = 10000.0f;
    app.head_dim = k_qsa_d;
    app.compress_ratio = 1;
    app.tokens = k_n;
    app.pos0 = 0;
    app.k_raw_tail = nullptr;
    app.k_pool_fp8 = d_pool.get();
    app.save_tail = false;
    attn::qsa_index_append(app, gpu.stream.get());

    attn::QsaIndexAppendBatch bapp{};
    bapp.layers = 1;
    bapp.k_raw[0] = d_k.get();
    bapp.k_norm_weight[0] = d_nw.get();
    bapp.k_norm_bias[0] = d_nb.get();
    bapp.k_raw_tail[0] = nullptr;
    bapp.k_pool_fp8[0] = d_pool_batch.get();
    bapp.norm_eps = k_eps;
    bapp.rotary_dim = 0;
    bapp.rope_theta = 10000.0f;
    bapp.head_dim = k_qsa_d;
    bapp.compress_ratio = 1;
    bapp.tokens = k_n;
    bapp.pos0 = 0;
    attn::qsa_index_append_batch(bapp, gpu.stream.get());

    const std::size_t ws_b = attn::qsa_index_select_scratch_bytes(k_m, k_n);
    DeviceArray<uint8_t> d_ws(ws_b);
    DeviceArray<int32_t> d_sel_sorted(k_m * k_budget), d_sel_unsorted(k_m * k_budget);
    DeviceArray<int32_t> d_cnt(k_m);

    auto run_sel = [&](bool sort_out, DeviceArray<int32_t>& dst) {
        attn::QsaIndexSelect sel{};
        sel.q_idx = d_q.get();
        sel.k_pool_fp8 = d_pool.get();
        sel.m = k_m;
        sel.q_heads = k_qh;
        sel.head_dim = k_qsa_d;
        sel.compress_ratio = 1;
        sel.budget_tokens = k_budget;
        sel.pos0 = k_n - k_m;
        sel.max_blocks = k_n;
        sel.scratch = d_ws.get();
        sel.scratch_bytes = ws_b;
        sel.selected_blocks = dst.get();
        sel.selected_counts = d_cnt.get();
        sel.sort_output = sort_out;
        sel.q_weights_bf16 = d_qw.get();
        sel.score_scale = score_scale;
        attn::qsa_index_select(sel, gpu.stream.get());
    };
    run_sel(true, d_sel_sorted);
    run_sel(false, d_sel_unsorted);
    gpu.sync();

    const auto got_pool = d_pool.download();
    const auto got_pool_b = d_pool_batch.download();
    SEPPIA_TEST_CHECK(got_pool == got_pool_b);

    std::vector<std::array<double, k_qsa_d>> ref_pool(k_n);
    double max_pool_diff = 0.0;
    for (int t = 0; t < k_n; ++t) {
        const std::size_t off = static_cast<std::size_t>(t) * k_qsa_d;
        double mean = 0.0;
        for (int d = 0; d < k_qsa_d; ++d) mean += k_raw[off + d];
        mean /= k_qsa_d;
        double var = 0.0;
        for (int d = 0; d < k_qsa_d; ++d) {
            const double diff = k_raw[off + d] - mean;
            var += diff * diff;
        }
        const double inv = 1.0 / std::sqrt(var / k_qsa_d + k_eps);
        for (int d = 0; d < k_qsa_d; ++d) {
            const float ln_val = static_cast<float>((k_raw[off + d] - mean) * inv * k_nw[d] + k_nb[d]);
            const float bf_val = __bfloat162float(__float2bfloat16_rn(ln_val));
            const double ev = fp8_e4m3_to_f32(f32_to_e4m3(bf_val));
            const double gv = fp8_e4m3_to_f32(got_pool[off + d]);
            max_pool_diff = std::max(max_pool_diff, std::abs(gv - ev));
            ref_pool[static_cast<std::size_t>(t)][static_cast<std::size_t>(d)] = gv;
        }
    }
    SEPPIA_TEST_CHECK(max_pool_diff < 5e-2);

    const auto got_cnt = d_cnt.download();
    const auto got_sorted = d_sel_sorted.download();
    const auto got_unsorted = d_sel_unsorted.download();
    for (int mi = 0; mi < k_m; ++mi) {
        const int n_vis = (k_n - k_m) + mi + 1;
        SEPPIA_TEST_EQ(got_cnt[mi], k_budget);
        std::vector<std::pair<double, int>> scored;
        scored.reserve(static_cast<std::size_t>(n_vis));
        for (int b = 0; b < n_vis; ++b) {
            double total = 0.0;
            for (int h = 0; h < k_qh; ++h) {
                const std::size_t q_off = (static_cast<std::size_t>(mi) * k_qh + h) * k_qsa_d;
                double dot = 0.0;
                for (int d = 0; d < k_qsa_d; ++d) {
                    dot += static_cast<double>(q_idx[q_off + d]) * ref_pool[static_cast<std::size_t>(b)][static_cast<std::size_t>(d)];
                }
                if (dot > 0.0) {
                    total += dot * static_cast<double>(q_w[static_cast<std::size_t>(mi) * k_qh + h]);
                }
            }
            scored.emplace_back(total * static_cast<double>(score_scale), b);
        }
        std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        });
        std::vector<int> ref_set(k_budget);
        for (int i = 0; i < k_budget; ++i) ref_set[static_cast<std::size_t>(i)] = scored[static_cast<std::size_t>(i)].second;
        std::sort(ref_set.begin(), ref_set.end());

        std::vector<int> got_s(got_sorted.begin() + mi * k_budget, got_sorted.begin() + (mi + 1) * k_budget);
        std::vector<int> got_u(got_unsorted.begin() + mi * k_budget, got_unsorted.begin() + (mi + 1) * k_budget);
        std::sort(got_s.begin(), got_s.end());
        std::sort(got_u.begin(), got_u.end());
        int overlap_s = 0;
        int overlap_u = 0;
        for (int idx : got_s) {
            SEPPIA_TEST_CHECK(idx >= 0 && idx < n_vis);
            if (std::binary_search(ref_set.begin(), ref_set.end(), idx)) ++overlap_s;
        }
        for (int idx : got_u) {
            SEPPIA_TEST_CHECK(idx >= 0 && idx < n_vis);
            if (std::binary_search(ref_set.begin(), ref_set.end(), idx)) ++overlap_u;
        }
        SEPPIA_TEST_CHECK(overlap_s >= k_budget - 8);
        SEPPIA_TEST_CHECK(overlap_u >= k_budget - 8);
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool fast_mode = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--fast") == 0) fast_mode = true;
    }
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("kernels_nemochonk_gdp", [&] {
        GpuContext gpu;
        test_wide_residual_kernels(fast_mode, gpu.stream.get());
        test_gdp_decode_prefill_and_commit(fast_mode, gpu.stream.get());
        test_aux_kernels(gpu.stream.get());
        test_nemochonk_dsa_indexer_2048(gpu, 447);
    });
}
