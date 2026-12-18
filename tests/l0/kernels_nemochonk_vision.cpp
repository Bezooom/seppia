#include "core/convert.h"
#include "core/memory.h"
#include "l0_common.h"
#include "models/nemochonk/arch.h"
#include "models/nemochonk/kernels.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;
namespace nc = seppia::models::nemochonk;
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

void test_pixtral_vision_kernels(bool fast_mode, Stream stream) {
    Rng rng(303);
    const int patch = 14;
    const int gh = 2;
    const int gw = fast_mode ? 2 : 4;
    const int h = gh * patch;
    const int w = gw * patch;
    const int hidden = 32;
    const int heads = 2;
    const int hd = hidden / heads;
    const int n_patches = gh * gw;

    std::vector<float> rgb(static_cast<std::size_t>(h) * w * 3u);
    std::vector<uint16_t> conv_w(static_cast<std::size_t>(hidden) * 3u * patch * patch);
    for (float& v : rgb) v = static_cast<float>(0.5 + 0.2 * rng.normal());
    for (uint16_t& v : conv_w) v = seppia::f32_to_bf16(static_cast<float>(0.05 * rng.normal()));

    auto d_rgb = upload(rgb);
    auto d_cw = upload(conv_w);
    cuda::DeviceBuffer d_patch(static_cast<std::size_t>(n_patches) * hidden * sizeof(uint16_t));
    knc::pixtral_patch_conv(static_cast<const float*>(d_rgb.data()), d_cw.data(), d_patch.data(), h,
                            w, patch, hidden, true, stream);
    CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
    const auto got_patch =
        download<uint16_t>(d_patch, static_cast<std::size_t>(n_patches) * hidden);

    for (int py = 0; py < gh; ++py) {
        for (int px = 0; px < gw; ++px) {
            const int pid = py * gw + px;
            for (int oc = 0; oc < hidden; ++oc) {
                double acc = 0.0;
                for (int c = 0; c < 3; ++c) {
                    for (int ky = 0; ky < patch; ++ky) {
                        for (int kx = 0; kx < patch; ++kx) {
                            const int iy = py * patch + ky;
                            const int ix = px * patch + kx;
                            const double raw = rgb[(static_cast<std::size_t>(iy) * w + ix) * 3u + c];
                            const double norm = (raw - nc::k_clip_mean[c]) / nc::k_clip_std[c];
                            const std::size_t widx =
                                ((static_cast<std::size_t>(oc) * 3u + c) * patch + ky) * patch + kx;
                            acc += norm * seppia::bf16_to_f32(conv_w[widx]);
                        }
                    }
                }
                SEPPIA_TEST_NEAR(seppia::bf16_to_f32(got_patch[static_cast<std::size_t>(pid) * hidden + oc]),
                                 static_cast<float>(acc), 5e-2f);
            }
        }
    }

    auto d_q = upload(got_patch);
    auto d_k = upload(got_patch);
    auto d_v = upload(got_patch);
    knc::pixtral_rope_2d_interleaved(d_q.data(), d_k.data(), gh, gw, heads, hd, 10000.0f, stream);
    cuda::DeviceBuffer d_attn(static_cast<std::size_t>(n_patches) * hidden * sizeof(uint16_t));
    knc::pixtral_vit_attn_bf16(d_q.data(), d_k.data(), d_v.data(), d_attn.data(), n_patches, heads,
                               hd, stream);

    const int mh = gh / 2;
    const int mw = gw / 2;
    cuda::DeviceBuffer d_merged(static_cast<std::size_t>(mh) * mw * 4u * hidden * sizeof(uint16_t));
    knc::pixtral_patch_merge_channel_major(d_attn.data(), d_merged.data(), gh, gw, hidden, 2,
                                           stream);
    CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));

    const auto got_attn =
        download<uint16_t>(d_attn, static_cast<std::size_t>(n_patches) * hidden);
    const auto got_merged =
        download<uint16_t>(d_merged, static_cast<std::size_t>(mh) * mw * 4u * hidden);

    for (int my = 0; my < mh; ++my) {
        for (int mx = 0; mx < mw; ++mx) {
            const int mid = my * mw + mx;
            for (int d = 0; d < hidden; ++d) {
                for (int dy = 0; dy < 2; ++dy) {
                    for (int dx = 0; dx < 2; ++dx) {
                        const int src_tok = (my * 2 + dy) * gw + (mx * 2 + dx);
                        const std::size_t src_off = static_cast<std::size_t>(src_tok) * hidden + d;
                        const std::size_t dst_off =
                            static_cast<std::size_t>(mid) * 4u * hidden +
                            static_cast<std::size_t>(d) * 4u + static_cast<std::size_t>(dy * 2 + dx);
                        SEPPIA_TEST_EQ(got_merged[dst_off], got_attn[src_off]);
                    }
                }
            }
        }
    }

    const int sc_h = 2;
    const int sc_w = 3;
    const int total_img_toks = sc_h * (sc_w + 1);
    std::vector<uint16_t> patches(static_cast<std::size_t>(sc_h) * sc_w * hidden);
    std::vector<uint16_t> brk(static_cast<std::size_t>(hidden), seppia::f32_to_bf16(7.0f));
    std::vector<uint16_t> end(static_cast<std::size_t>(hidden), seppia::f32_to_bf16(9.0f));
    for (int i = 0; i < sc_h * sc_w; ++i) {
        for (int d = 0; d < hidden; ++d) {
            patches[static_cast<std::size_t>(i) * hidden + d] =
                seppia::f32_to_bf16(static_cast<float>(100 + i));
        }
    }
    auto d_patches = upload(patches);
    auto d_brk = upload(brk);
    auto d_end = upload(end);
    std::vector<uint16_t> host_hidden(static_cast<std::size_t>(total_img_toks + 2) * hidden,
                                      seppia::f32_to_bf16(-1.0f));
    auto d_hidden = upload(host_hidden);

    knc::pixtral_scatter_image_tokens(d_hidden.data(), d_patches.data(), d_brk.data(), d_end.data(),
                                      1, 0, 5, sc_h, sc_w, hidden, stream);
    knc::pixtral_scatter_image_tokens(d_hidden.data(), d_patches.data(), d_brk.data(), d_end.data(),
                                      6, 5, total_img_toks - 5, sc_h, sc_w, hidden, stream);
    CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
    const auto got_h =
        download<uint16_t>(d_hidden, static_cast<std::size_t>(total_img_toks + 2) * hidden);

    SEPPIA_TEST_NEAR(seppia::bf16_to_f32(got_h[0]), -1.0f, 1e-5f);
    SEPPIA_TEST_NEAR(seppia::bf16_to_f32(got_h[1 * hidden]), 100.0f, 1e-5f);
    SEPPIA_TEST_NEAR(seppia::bf16_to_f32(got_h[3 * hidden]), 102.0f, 1e-5f);
    SEPPIA_TEST_NEAR(seppia::bf16_to_f32(got_h[4 * hidden]), 7.0f, 1e-5f);
    SEPPIA_TEST_NEAR(seppia::bf16_to_f32(got_h[5 * hidden]), 103.0f, 1e-5f);
    SEPPIA_TEST_NEAR(seppia::bf16_to_f32(got_h[8 * hidden]), 9.0f, 1e-5f);
    SEPPIA_TEST_NEAR(seppia::bf16_to_f32(got_h[9 * hidden]), -1.0f, 1e-5f);
}

}  // namespace

int main(int argc, char** argv) {
    bool fast_mode = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--fast") == 0) fast_mode = true;
    }
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("kernels_nemochonk_vision", [&] {
        GpuContext gpu;
        test_pixtral_vision_kernels(fast_mode, gpu.stream.get());
    });
}
