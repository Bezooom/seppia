#include "models/deepseek/vision.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/checkpoint.h"
#include "core/cuda_check.h"
#include "image/image.h"
#include "kernels/blas/blas.h"
#include "kernels/norm/norm.h"
#include "kernels/rope/rope.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace seppia::models::deepseek {
namespace {

void load_bf16_matrix(const checkpoint::Bundle& b, std::initializer_list<std::string_view> names,
                      std::size_t rows, std::size_t cols, std::byte* dst) {
    const std::size_t n = rows * cols;
    const checkpoint::TensorInfo* ti = vision_host::find_first(b, names);
    if (ti == nullptr) {
        std::memset(dst, 0, n * sizeof(uint16_t));
        return;
    }
    const auto vals = vision_host::read_f32(b, names, n, "deepseek::vision");
    auto* out = reinterpret_cast<__nv_bfloat16*>(dst);
    for (std::size_t i = 0; i < n; ++i) out[i] = __float2bfloat16_rn(vals[i]);
}

void load_f32_vec(const checkpoint::Bundle& b, std::initializer_list<std::string_view> names,
                  std::size_t n, float fill_val, std::byte* dst) {
    const checkpoint::TensorInfo* ti = vision_host::find_first(b, names);
    auto* out = reinterpret_cast<float*>(dst);
    if (ti == nullptr) {
        std::fill_n(out, n, fill_val);
        return;
    }
    const auto vals = vision_host::read_f32(b, names, n, "deepseek::vision");
    std::memcpy(out, vals.data(), n * sizeof(float));
}

}  // namespace

VisionEncoder::VisionEncoder(const std::filesystem::path& path, const VisionConfig& vcfg,
                             int llm_hidden, const gpu::Facts& facts, const gpu::Paths& paths,
                             Stream stream, bool allow_resident)
    : cfg_(vcfg), llm_hidden_(llm_hidden), facts_(facts), paths_(paths), stream_(stream) {
    checkpoint::Bundle bundle(path);
    const std::size_t d = static_cast<std::size_t>(cfg_.hidden_size);
    const std::size_t inter = static_cast<std::size_t>(cfg_.intermediate_size);
    const std::size_t patch_in =
        static_cast<std::size_t>(3 * cfg_.patch_size * cfg_.patch_size);
    const std::size_t merge_in =
        static_cast<std::size_t>(cfg_.merge_size * cfg_.merge_size) * d;
    const std::size_t llm_d = static_cast<std::size_t>(llm_hidden_);

    Bump pro_b;
    (void)vision_host::alloc_off(pro_b, d * patch_in * sizeof(uint16_t));
    prologue_off_ = 0;
    prologue_bytes_ = pro_b.offset;

    Bump lay_b;
    layer_off_.ln1_w = vision_host::alloc_off(lay_b, d * sizeof(float));
    layer_off_.ln2_w = vision_host::alloc_off(lay_b, d * sizeof(float));
    layer_off_.wqkv = vision_host::alloc_off(lay_b, 3u * d * d * sizeof(uint16_t));
    layer_off_.wo = vision_host::alloc_off(lay_b, d * d * sizeof(uint16_t));
    layer_off_.w_gate_up = vision_host::alloc_off(lay_b, 2u * inter * d * sizeof(uint16_t));
    layer_off_.w_down = vision_host::alloc_off(lay_b, d * inter * sizeof(uint16_t));
    layers_off_ = prologue_bytes_;
    layer_stride_bytes_ = lay_b.offset;

    Bump ep_b;
    epi_off_.post_ln_w = vision_host::alloc_off(ep_b, d * sizeof(float));
    epi_off_.aligner_fc1 = vision_host::alloc_off(ep_b, llm_d * merge_in * sizeof(uint16_t));
    epi_off_.aligner_fc2 = vision_host::alloc_off(ep_b, llm_d * llm_d * sizeof(uint16_t));
    epi_off_.img_start = vision_host::alloc_off(ep_b, llm_d * sizeof(uint16_t));
    epi_off_.img_newline = vision_host::alloc_off(ep_b, llm_d * sizeof(uint16_t));
    epi_off_.img_end = vision_host::alloc_off(ep_b, llm_d * sizeof(uint16_t));
    epilogue_off_ = layers_off_ + static_cast<std::size_t>(cfg_.num_layers) * layer_stride_bytes_;
    epilogue_bytes_ = ep_b.offset;
    total_bytes_ = epilogue_off_ + epilogue_bytes_;

    std::byte* host = storage_.alloc_host(total_bytes_, "deepseek_vision_unpinned", true);
    load_bf16_matrix(bundle,
                     {"vision_model.patch_embed.proj.weight", "vision_tower.patch_embed.weight",
                      "v.patch_embd.weight"},
                     d, patch_in, host + prologue_off_);

    vision_host::run_parallel_load(
        cfg_.num_layers,
        [&](int l) {
            std::byte* lb =
                host + layers_off_ + static_cast<std::size_t>(l) * layer_stride_bytes_;
            const std::string pfx = "vision_model.layers." + std::to_string(l) + ".";
            const std::string gp = "v.blk." + std::to_string(l) + ".";
            load_f32_vec(bundle, {pfx + "norm1.weight", gp + "ln1.weight"}, d, 1.0f,
                         lb + layer_off_.ln1_w);
            load_f32_vec(bundle, {pfx + "norm2.weight", gp + "ln2.weight"}, d, 1.0f,
                         lb + layer_off_.ln2_w);
            load_bf16_matrix(bundle, {pfx + "attn.qkv.weight", gp + "attn_qkv.weight"}, 3u * d, d,
                             lb + layer_off_.wqkv);
            load_bf16_matrix(bundle, {pfx + "attn.proj.weight", gp + "attn_out.weight"}, d, d,
                             lb + layer_off_.wo);
            load_bf16_matrix(bundle, {pfx + "mlp.gate_up_proj.weight", gp + "ffn_gate_up.weight"},
                             2u * inter, d, lb + layer_off_.w_gate_up);
            load_bf16_matrix(bundle, {pfx + "mlp.down_proj.weight", gp + "ffn_down.weight"}, d,
                             inter, lb + layer_off_.w_down);
        },
        [&] {
            std::byte* eb = host + epilogue_off_;
            load_f32_vec(bundle, {"vision_model.post_norm.weight", "v.post_ln.weight"}, d, 1.0f,
                         eb + epi_off_.post_ln_w);
            load_bf16_matrix(bundle, {"aligner.fc1.weight", "mm.0.weight"}, llm_d, merge_in,
                             eb + epi_off_.aligner_fc1);
            load_bf16_matrix(bundle, {"aligner.fc2.weight", "mm.2.weight"}, llm_d, llm_d,
                             eb + epi_off_.aligner_fc2);
            load_bf16_matrix(bundle, {"image_start", "aligner.image_start"}, 1, llm_d,
                             eb + epi_off_.img_start);
            load_bf16_matrix(bundle, {"image_newline", "aligner.image_newline"}, 1, llm_d,
                             eb + epi_off_.img_newline);
            load_bf16_matrix(bundle, {"image_end", "aligner.image_end"}, 1, llm_d,
                             eb + epi_off_.img_end);
        });

    has_weights_ = true;
    if (allow_resident) (void)storage_.try_promote_resident(stream_);
}

cuda::DeviceBuffer VisionEncoder::encode(const uint8_t* rgb, int height_px, int width_px) {
    SEPPIA_CHECK(rgb != nullptr && height_px > 0 && width_px > 0,
                 "deepseek::VisionEncoder::encode: invalid image dimensions");
    const int p = cfg_.patch_size;
    const int m = cfg_.merge_size;
    const int grid_h = (height_px + p - 1) / p;
    const int grid_w = (width_px + p - 1) / p;
    const int llm_h = (grid_h + m - 1) / m;
    const int llm_w = (grid_w + m - 1) / m;
    const int n_patches = grid_h * grid_w;
    const int n_llm_tokens = llm_h * (llm_w + 1) + 2;
    const int d = cfg_.hidden_size;
    const int inter = cfg_.intermediate_size;
    const int patch_in = 3 * p * p;

    cuda::DeviceBuffer rgb_dev(static_cast<std::size_t>(height_px) * width_px * 3u);
    CUDA_CHECK(cudaMemcpyAsync(rgb_dev.data(), rgb, rgb_dev.bytes(), cudaMemcpyHostToDevice,
                               stream_));

    const std::size_t stage_bytes =
        std::max({prologue_bytes_, layer_stride_bytes_, epilogue_bytes_});
    cuda::DeviceBuffer stage_buf(storage_.is_resident() ? 0u : (2u * stage_bytes));
    std::byte* slots[2] = {
        storage_.is_resident() ? nullptr : static_cast<std::byte*>(stage_buf.data()),
        storage_.is_resident() ? nullptr
                               : (static_cast<std::byte*>(stage_buf.data()) + stage_bytes),
    };

    cuda::DeviceBuffer blas_ws(vision_host::k_blas_ws_bytes);
    cuda::DeviceBuffer patches_dev(static_cast<std::size_t>(n_patches) * patch_in * sizeof(uint16_t));
    cuda::DeviceBuffer hpos_dev(static_cast<std::size_t>(n_patches) * sizeof(int32_t));
    cuda::DeviceBuffer wpos_dev(static_cast<std::size_t>(n_patches) * sizeof(int32_t));
    cuda::DeviceBuffer x_dev(static_cast<std::size_t>(n_patches) * d * sizeof(uint16_t));
    cuda::DeviceBuffer xn_dev(static_cast<std::size_t>(n_patches) * d * sizeof(uint16_t));
    cuda::DeviceBuffer qkv_dev(static_cast<std::size_t>(n_patches) * 3u * d * sizeof(uint16_t));
    cuda::DeviceBuffer attn_out(static_cast<std::size_t>(n_patches) * d * sizeof(uint16_t));
    cuda::DeviceBuffer gu_dev(static_cast<std::size_t>(n_patches) * 2u * inter * sizeof(uint16_t));
    cuda::DeviceBuffer act_dev(static_cast<std::size_t>(n_patches) * inter * sizeof(uint16_t));

    vk::patchify_rgb_gray_pad(static_cast<const uint8_t*>(rgb_dev.data()), height_px, width_px, p,
                              grid_h, grid_w, patches_dev.data(),
                              static_cast<int32_t*>(hpos_dev.data()),
                              static_cast<int32_t*>(wpos_dev.data()), stream_);

    streamer_.begin_prologue_and_layer0(storage_, slots[1], slots[0], prologue_off_,
                                        prologue_bytes_, layers_off_, layer_stride_bytes_, stream_);
    streamer_.finish_prologue(storage_, stream_);
    const std::byte* pro_base =
        storage_.is_resident() ? (storage_.resident_base() + prologue_off_) : slots[1];
    kernels::blas::bf16_gemm(patches_dev.data(), patch_in, pro_base, patch_in, x_dev.data(), d,
                             false, n_patches, d, patch_in, blas_ws.data(), blas_ws.bytes(),
                             stream_, paths_.prefill_gemm, facts_.sms);

    for (int l = 0; l < cfg_.num_layers; ++l) {
        const std::byte* lb = streamer_.acquire_layer(storage_, l, cfg_.num_layers, slots,
                                                      layers_off_, layer_stride_bytes_, stream_);
        kernels::norm::rms_norm(static_cast<const __nv_bfloat16*>(x_dev.data()),
                                reinterpret_cast<const float*>(lb + layer_off_.ln1_w), n_patches, d,
                                cfg_.rms_norm_eps, static_cast<__nv_bfloat16*>(xn_dev.data()),
                                stream_);
        kernels::blas::bf16_gemm(xn_dev.data(), d, lb + layer_off_.wqkv, d, qkv_dev.data(), 3 * d,
                                 false, n_patches, 3 * d, d, blas_ws.data(), blas_ws.bytes(),
                                 stream_, paths_.prefill_gemm, facts_.sms);

        auto* q_ptr = static_cast<__nv_bfloat16*>(qkv_dev.data());
        auto* k_ptr = q_ptr + d;
        auto* v_ptr = q_ptr + 2 * d;
        kernels::rope::Args2d r2d{};
        r2d.q = q_ptr;
        r2d.k = k_ptr;
        r2d.hpos = static_cast<const int32_t*>(hpos_dev.data());
        r2d.wpos = static_cast<const int32_t*>(wpos_dev.data());
        r2d.tokens = n_patches;
        r2d.q_heads = cfg_.num_heads;
        r2d.kv_heads = cfg_.num_heads;
        r2d.head_dim = cfg_.head_dim;
        r2d.q_row_stride = 3 * d;
        r2d.k_row_stride = 3 * d;
        r2d.theta = cfg_.rope_theta;
        kernels::rope::apply_2d_neox(r2d, stream_);

        vk::vit_attention_bf16(q_ptr, k_ptr, v_ptr, n_patches, cfg_.num_heads, cfg_.head_dim,
                               attn_out.data(), stream_);
        kernels::blas::bf16_gemm(attn_out.data(), d, lb + layer_off_.wo, d, xn_dev.data(), d, false,
                                 n_patches, d, d, blas_ws.data(), blas_ws.bytes(), stream_,
                                 paths_.prefill_gemm, facts_.sms);
        kernels::norm::add_inplace(static_cast<__nv_bfloat16*>(x_dev.data()),
                                   static_cast<const __nv_bfloat16*>(xn_dev.data()),
                                   static_cast<std::size_t>(n_patches) * d, stream_);

        kernels::norm::rms_norm(static_cast<const __nv_bfloat16*>(x_dev.data()),
                                reinterpret_cast<const float*>(lb + layer_off_.ln2_w), n_patches, d,
                                cfg_.rms_norm_eps, static_cast<__nv_bfloat16*>(xn_dev.data()),
                                stream_);
        kernels::blas::bf16_gemm(xn_dev.data(), d, lb + layer_off_.w_gate_up, d, gu_dev.data(),
                                 2 * inter, false, n_patches, 2 * inter, d, blas_ws.data(),
                                 blas_ws.bytes(), stream_, paths_.prefill_gemm, facts_.sms);
        vk::vit_swiglu_bf16(gu_dev.data(), n_patches, inter, act_dev.data(), stream_);
        kernels::blas::bf16_gemm(act_dev.data(), inter, lb + layer_off_.w_down, inter, xn_dev.data(),
                                 d, false, n_patches, d, inter, blas_ws.data(), blas_ws.bytes(),
                                 stream_, paths_.prefill_gemm, facts_.sms);
        kernels::norm::add_inplace(static_cast<__nv_bfloat16*>(x_dev.data()),
                                   static_cast<const __nv_bfloat16*>(xn_dev.data()),
                                   static_cast<std::size_t>(n_patches) * d, stream_);
        streamer_.release_layer(storage_, l, stream_);
    }

    const std::byte* ep_base = streamer_.acquire_epilogue(storage_, cfg_.num_layers, slots[0],
                                                          epilogue_off_, epilogue_bytes_, stream_);
    kernels::norm::rms_norm(static_cast<const __nv_bfloat16*>(x_dev.data()),
                            reinterpret_cast<const float*>(ep_base + epi_off_.post_ln_w), n_patches,
                            d, cfg_.rms_norm_eps, static_cast<__nv_bfloat16*>(xn_dev.data()),
                            stream_);

    const int merged_toks = llm_h * llm_w;
    const int merge_in = m * m * d;
    cuda::DeviceBuffer merged_dev(static_cast<std::size_t>(merged_toks) * merge_in *
                                  sizeof(uint16_t));
    cuda::DeviceBuffer fc1_dev(static_cast<std::size_t>(merged_toks) * llm_hidden_ *
                               sizeof(uint16_t));
    cuda::DeviceBuffer fc2_dev(static_cast<std::size_t>(merged_toks) * llm_hidden_ *
                               sizeof(uint16_t));
    cuda::DeviceBuffer out_dev(static_cast<std::size_t>(n_llm_tokens) * llm_hidden_ *
                               sizeof(uint16_t));

    vk::vit_spatial_merge_3x3(xn_dev.data(), grid_h, grid_w, d, merged_dev.data(), stream_);
    kernels::blas::bf16_gemm(merged_dev.data(), merge_in, ep_base + epi_off_.aligner_fc1, merge_in,
                             fc1_dev.data(), llm_hidden_, false, merged_toks, llm_hidden_, merge_in,
                             blas_ws.data(), blas_ws.bytes(), stream_, paths_.prefill_gemm,
                             facts_.sms);
    vk::vit_gelu_bf16(fc1_dev.data(), merged_toks * llm_hidden_, fc1_dev.data(), stream_);
    kernels::blas::bf16_gemm(fc1_dev.data(), llm_hidden_, ep_base + epi_off_.aligner_fc2,
                             llm_hidden_, fc2_dev.data(), llm_hidden_, false, merged_toks,
                             llm_hidden_, llm_hidden_, blas_ws.data(), blas_ws.bytes(), stream_,
                             paths_.prefill_gemm, facts_.sms);
    vk::vit_pack_image_tokens(fc2_dev.data(), llm_h, llm_w, llm_hidden_,
                              ep_base + epi_off_.img_start, ep_base + epi_off_.img_newline,
                              ep_base + epi_off_.img_end, out_dev.data(), stream_);
    streamer_.finish_epilogue(storage_, stream_);
    return out_dev;
}

}  // namespace seppia::models::deepseek
