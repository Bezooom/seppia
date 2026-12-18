#include "core/convert.h"
#include "core/memory.h"
#include "kernels/common/slot_input.h"
#include "kernels/common/tree_spec.h"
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
        .qkv_stash = d_qkv.data(),
        .a_stash = d_a.data(),
        .b_stash = d_b.data(),
        .conv_in_stash = nullptr,
        .conv_w = nullptr,
        .neg_exp_a = static_cast<const float*>(d_neg_a.data()),
        .dt_bias = static_cast<const float*>(d_dt.data()),
        .conv_state_src = nullptr,
        .conv_state_dst = nullptr,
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
    });
}
