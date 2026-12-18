#include "models/nemochonk/vision.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/checkpoint.h"
#include "core/cuda_check.h"
#include "core/perf.h"
#include "image/image.h"
#include "kernels/blas/blas.h"
#include "kernels/norm/norm.h"
#include "models/nemochonk/kernels.h"
#include "models/nemochonk/names.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace seppia::models::nemochonk {
namespace {

void load_bf16_matrix(const checkpoint::Bundle& b, std::initializer_list<std::string_view> names,
                      std::size_t rows, std::size_t cols, std::byte* dst) {
    const std::size_t n = rows * cols;
    const checkpoint::TensorInfo* ti = vision_host::find_first(b, names);
    if (ti == nullptr) {
        std::memset(dst, 0, n * sizeof(uint16_t));
        return;
    }
    const auto vals = vision_host::read_f32(b, names, n, "nemochonk::vision");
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
    const auto vals = vision_host::read_f32(b, names, n, "nemochonk::vision");
    std::memcpy(out, vals.data(), n * sizeof(float));
}

}  // namespace

bool has_vision_weights(const std::filesystem::path& path) {
    if (path.empty()) return false;
    std::error_code ec;
    if (!std::filesystem::exists(path, ec) || ec) return false;
    try {
        const checkpoint::Bundle bundle(path);
        for (const std::string_view name : bundle.names()) {
            if (is_vision_key(name)) return true;
        }
    } catch (...) {
    }
    return false;
}

std::optional<std::filesystem::path> find_vision_weights(const std::filesystem::path& model_path) {
    if (model_path.empty()) return std::nullopt;
    if (has_vision_weights(model_path)) return model_path;
    const std::filesystem::path dir =
        std::filesystem::is_directory(model_path) ? model_path : model_path.parent_path();
    std::error_code ec;
    if (!std::filesystem::is_directory(dir, ec) || ec) return std::nullopt;
    for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
        if (ec) break;
        if (!entry.is_regular_file(ec) || ec) continue;
        const std::string fname = entry.path().filename().string();
        if (fname.find("mmproj") != std::string::npos && entry.path().extension() == ".gguf") {
            if (has_vision_weights(entry.path())) return entry.path();
        }
    }
    return std::nullopt;
}

VisionEncoder::VisionEncoder(const std::filesystem::path& path, const VisionConfig& vcfg,
                             int llm_hidden, const gpu::Facts& facts, const gpu::Paths& paths,
                             Stream stream, bool allow_resident)
    : cfg_(vcfg), llm_hidden_(llm_hidden), facts_(facts), paths_(paths), stream_(stream) {
    checkpoint::Bundle bundle(path);
    const std::size_t d = static_cast<std::size_t>(cfg_.hidden);
    const std::size_t inter = static_cast<std::size_t>(cfg_.ffn_hidden);
    const std::size_t patch_in = static_cast<std::size_t>(3 * cfg_.patch_size * cfg_.patch_size);
    const std::size_t merge_in =
        static_cast<std::size_t>(cfg_.spatial_merge * cfg_.spatial_merge) * d;
    const std::size_t llm_d = static_cast<std::size_t>(llm_hidden_);

    Bump pro_b;
    (void)vision_host::alloc_off(pro_b, d * patch_in * sizeof(uint16_t));
    ln_pre_off_ = vision_host::alloc_off(pro_b, d * sizeof(float));
    prologue_off_ = 0;
    prologue_bytes_ = pro_b.offset;

    Bump lay_b;
    layer_off_.ln1_w = vision_host::alloc_off(lay_b, d * sizeof(float));
    layer_off_.ln2_w = vision_host::alloc_off(lay_b, d * sizeof(float));
    layer_off_.wq = vision_host::alloc_off(lay_b, d * d * sizeof(uint16_t));
    layer_off_.wk = vision_host::alloc_off(lay_b, d * d * sizeof(uint16_t));
    layer_off_.wv = vision_host::alloc_off(lay_b, d * d * sizeof(uint16_t));
    layer_off_.wo = vision_host::alloc_off(lay_b, d * d * sizeof(uint16_t));
    layer_off_.w_gate = vision_host::alloc_off(lay_b, inter * d * sizeof(uint16_t));
    layer_off_.w_up = vision_host::alloc_off(lay_b, inter * d * sizeof(uint16_t));
    layer_off_.w_down = vision_host::alloc_off(lay_b, d * inter * sizeof(uint16_t));
    layers_off_ = prologue_bytes_;
    layer_stride_bytes_ = lay_b.offset;

    Bump ep_b;
    epi_off_.pre_mm_norm_w = vision_host::alloc_off(ep_b, d * sizeof(float));
    epi_off_.patch_merge_w = vision_host::alloc_off(ep_b, d * merge_in * sizeof(uint16_t));
    epi_off_.adapter_in_w = vision_host::alloc_off(ep_b, llm_d * d * sizeof(uint16_t));
    epi_off_.adapter_out_w = vision_host::alloc_off(ep_b, llm_d * llm_d * sizeof(uint16_t));
    epilogue_off_ = layers_off_ + static_cast<std::size_t>(cfg_.num_layers) * layer_stride_bytes_;
    epilogue_bytes_ = ep_b.offset;
    total_bytes_ = epilogue_off_ + epilogue_bytes_;

    std::byte* host = storage_.alloc_host(total_bytes_, "nemochonk_vision_unpinned", true);
    load_bf16_matrix(bundle,
                     {"vision_encoder.patch_conv.weight",
                      "mm_embeddings.vision_encoder.patch_conv.weight", "v.patch_embd.weight"},
                     d, patch_in, host + prologue_off_);
    load_f32_vec(bundle,
                 {"vision_encoder.ln_pre.weight", "mm_embeddings.vision_encoder.ln_pre.weight",
                  "v.pre_ln.weight"},
                 d, 1.0f, host + prologue_off_ + ln_pre_off_);

    vision_host::run_parallel_load(
        cfg_.num_layers,
        [&](int l) {
            std::byte* lb =
                host + layers_off_ + static_cast<std::size_t>(l) * layer_stride_bytes_;
            const std::string p0 = "vision_encoder.transformer.layers." + std::to_string(l) + ".";
            const std::string p1 = "mm_embeddings." + p0;
            const std::string gp = "v.blk." + std::to_string(l) + ".";
            load_f32_vec(bundle, {p0 + "attention_norm.weight", p1 + "attention_norm.weight",
                                  gp + "ln1.weight"},
                         d, 1.0f, lb + layer_off_.ln1_w);
            load_f32_vec(bundle, {p0 + "ffn_norm.weight", p1 + "ffn_norm.weight", gp + "ln2.weight"},
                         d, 1.0f, lb + layer_off_.ln2_w);
            load_bf16_matrix(bundle,
                             {p0 + "attention.wq.weight", p1 + "attention.wq.weight",
                              gp + "attn_q.weight"},
                             d, d, lb + layer_off_.wq);
            load_bf16_matrix(bundle,
                             {p0 + "attention.wk.weight", p1 + "attention.wk.weight",
                              gp + "attn_k.weight"},
                             d, d, lb + layer_off_.wk);
            load_bf16_matrix(bundle,
                             {p0 + "attention.wv.weight", p1 + "attention.wv.weight",
                              gp + "attn_v.weight"},
                             d, d, lb + layer_off_.wv);
            load_bf16_matrix(bundle,
                             {p0 + "attention.wo.weight", p1 + "attention.wo.weight",
                              gp + "attn_out.weight"},
                             d, d, lb + layer_off_.wo);
            load_bf16_matrix(bundle,
                             {p0 + "feed_forward.w1.weight", p1 + "feed_forward.w1.weight",
                              gp + "ffn_gate.weight"},
                             inter, d, lb + layer_off_.w_gate);
            load_bf16_matrix(bundle,
                             {p0 + "feed_forward.w3.weight", p1 + "feed_forward.w3.weight",
                              gp + "ffn_up.weight"},
                             inter, d, lb + layer_off_.w_up);
            load_bf16_matrix(bundle,
                             {p0 + "feed_forward.w2.weight", p1 + "feed_forward.w2.weight",
                              gp + "ffn_down.weight"},
                             d, inter, lb + layer_off_.w_down);
        },
        [&] {
            std::byte* eb = host + epilogue_off_;
            load_f32_vec(bundle,
                         {"pre_mm_projector_norm.weight",
                          "mm_embeddings.pre_mm_projector_norm.weight", "v.post_ln.weight",
                          "mm.norm.weight"},
                         d, 1.0f, eb + epi_off_.pre_mm_norm_w);
            load_bf16_matrix(bundle,
                             {"patch_merger.merging_layer.weight",
                              "mm_embeddings.patch_merger.merging_layer.weight",
                              "mm.patch_merger.weight"},
                             d, merge_in, eb + epi_off_.patch_merge_w);
            load_bf16_matrix(bundle,
                             {"vision_language_adapter.w_in.weight",
                              "vision_language_projection.0.weight", "mm.0.weight"},
                             llm_d, d, eb + epi_off_.adapter_in_w);
            load_bf16_matrix(bundle,
                             {"vision_language_adapter.w_out.weight",
                              "vision_language_projection.2.weight", "mm.2.weight"},
                             llm_d, llm_d, eb + epi_off_.adapter_out_w);
        });

    if (allow_resident) {
        if (!storage_.try_promote_resident(stream_)) {
            perf::state().note("vision_streaming",
                               "nemochonk: Pixtral ViT weights kept in host RAM (streaming mode)");
        }
    } else {
        perf::state().note("vision_streaming",
                           "nemochonk: Pixtral ViT running in host-streaming mode");
    }
}

EncodedVisionImage VisionEncoder::encode(const uint8_t* rgb, int height_px, int width_px) {
    SEPPIA_CHECK(rgb != nullptr && height_px > 0 && width_px > 0,
                 "nemochonk::VisionEncoder::encode: invalid image dimensions");
    const image::GridSpec gs = vision_grid_spec(cfg_);
    const image::GridDims gd = gs.dims(height_px, width_px);
    const int merged_h = gd.rows;
    const int merged_w = gd.cols;
    const int grid_h = merged_h * cfg_.spatial_merge;
    const int grid_w = merged_w * cfg_.spatial_merge;
    const int target_h = grid_h * cfg_.patch_size;
    const int target_w = grid_w * cfg_.patch_size;
    const int n_patches = grid_h * grid_w;
    const int merged_tokens = merged_h * merged_w;
    const int d = cfg_.hidden;
    const int inter = cfg_.ffn_hidden;

    const std::vector<float> resized = image::resize_bicubic_opencv(
        std::span<const uint8_t>(rgb, static_cast<std::size_t>(height_px) *
                                          static_cast<std::size_t>(width_px) * 3u),
        height_px, width_px, target_h, target_w);

    cuda::DeviceBuffer rgb_f32_dev(resized.size() * sizeof(float));
    CUDA_CHECK(cudaMemcpyAsync(rgb_f32_dev.data(), resized.data(), rgb_f32_dev.bytes(),
                               cudaMemcpyHostToDevice, stream_));

    const std::size_t stage_bytes =
        std::max({prologue_bytes_, layer_stride_bytes_, epilogue_bytes_});
    cuda::DeviceBuffer stage_buf(storage_.is_resident() ? 0u : (2u * stage_bytes));
    std::byte* slots[2] = {
        storage_.is_resident() ? nullptr : static_cast<std::byte*>(stage_buf.data()),
        storage_.is_resident() ? nullptr
                               : (static_cast<std::byte*>(stage_buf.data()) + stage_bytes),
    };

    cuda::DeviceBuffer blas_ws(vision_host::k_blas_ws_bytes);
    cuda::DeviceBuffer x_dev(static_cast<std::size_t>(n_patches) * d * sizeof(uint16_t));
    cuda::DeviceBuffer xn_dev(static_cast<std::size_t>(n_patches) * d * sizeof(uint16_t));
    cuda::DeviceBuffer q_dev(static_cast<std::size_t>(n_patches) * d * sizeof(uint16_t));
    cuda::DeviceBuffer k_dev(static_cast<std::size_t>(n_patches) * d * sizeof(uint16_t));
    cuda::DeviceBuffer v_dev(static_cast<std::size_t>(n_patches) * d * sizeof(uint16_t));
    cuda::DeviceBuffer attn_out(static_cast<std::size_t>(n_patches) * d * sizeof(uint16_t));
    cuda::DeviceBuffer gate_dev(static_cast<std::size_t>(n_patches) * inter * sizeof(uint16_t));
    cuda::DeviceBuffer up_dev(static_cast<std::size_t>(n_patches) * inter * sizeof(uint16_t));

    streamer_.begin_prologue_and_layer0(storage_, slots[1], slots[0], prologue_off_,
                                        prologue_bytes_, layers_off_, layer_stride_bytes_, stream_);
    streamer_.finish_prologue(storage_, stream_);
    const std::byte* pro_base =
        storage_.is_resident() ? (storage_.resident_base() + prologue_off_) : slots[1];

    kernels_nc::pixtral_patch_conv(static_cast<const float*>(rgb_f32_dev.data()), pro_base,
                                   xn_dev.data(), target_h, target_w, cfg_.patch_size, d, true,
                                   stream_);
    kernels::norm::rms_norm(static_cast<const __nv_bfloat16*>(xn_dev.data()),
                            reinterpret_cast<const float*>(pro_base + ln_pre_off_), n_patches, d,
                            cfg_.norm_eps, static_cast<__nv_bfloat16*>(x_dev.data()),
                            static_cast<cudaStream_t>(stream_));

    for (int l = 0; l < cfg_.num_layers; ++l) {
        const std::byte* lb = streamer_.acquire_layer(storage_, l, cfg_.num_layers, slots,
                                                      layers_off_, layer_stride_bytes_, stream_);
        kernels::norm::rms_norm(static_cast<const __nv_bfloat16*>(x_dev.data()),
                                reinterpret_cast<const float*>(lb + layer_off_.ln1_w), n_patches, d,
                                cfg_.norm_eps, static_cast<__nv_bfloat16*>(xn_dev.data()),
                                static_cast<cudaStream_t>(stream_));

        kernels::blas::bf16_gemm(xn_dev.data(), d, lb + layer_off_.wq, d, q_dev.data(), d, false,
                                 n_patches, d, d, blas_ws.data(), blas_ws.bytes(), stream_,
                                 paths_.prefill_gemm, facts_.sms);
        kernels::blas::bf16_gemm(xn_dev.data(), d, lb + layer_off_.wk, d, k_dev.data(), d, false,
                                 n_patches, d, d, blas_ws.data(), blas_ws.bytes(), stream_,
                                 paths_.prefill_gemm, facts_.sms);
        kernels::blas::bf16_gemm(xn_dev.data(), d, lb + layer_off_.wv, d, v_dev.data(), d, false,
                                 n_patches, d, d, blas_ws.data(), blas_ws.bytes(), stream_,
                                 paths_.prefill_gemm, facts_.sms);

        kernels_nc::pixtral_rope_2d_interleaved(q_dev.data(), k_dev.data(), grid_h, grid_w,
                                                cfg_.heads, cfg_.head_dim, cfg_.rope_theta,
                                                stream_);
        kernels_nc::pixtral_vit_attn_bf16(q_dev.data(), k_dev.data(), v_dev.data(),
                                          attn_out.data(), n_patches, cfg_.heads, cfg_.head_dim,
                                          stream_);

        kernels::blas::bf16_gemm(attn_out.data(), d, lb + layer_off_.wo, d, xn_dev.data(), d, false,
                                 n_patches, d, d, blas_ws.data(), blas_ws.bytes(), stream_,
                                 paths_.prefill_gemm, facts_.sms);
        kernels::norm::add_inplace(static_cast<__nv_bfloat16*>(x_dev.data()),
                                   static_cast<const __nv_bfloat16*>(xn_dev.data()),
                                   static_cast<std::size_t>(n_patches) * d,
                                   static_cast<cudaStream_t>(stream_));

        kernels::norm::rms_norm(static_cast<const __nv_bfloat16*>(x_dev.data()),
                                reinterpret_cast<const float*>(lb + layer_off_.ln2_w), n_patches, d,
                                cfg_.norm_eps, static_cast<__nv_bfloat16*>(xn_dev.data()),
                                static_cast<cudaStream_t>(stream_));
        kernels::blas::bf16_gemm(xn_dev.data(), d, lb + layer_off_.w_gate, d, gate_dev.data(),
                                 inter, false, n_patches, inter, d, blas_ws.data(), blas_ws.bytes(),
                                 stream_, paths_.prefill_gemm, facts_.sms);
        kernels::blas::bf16_gemm(xn_dev.data(), d, lb + layer_off_.w_up, d, up_dev.data(), inter,
                                 false, n_patches, inter, d, blas_ws.data(), blas_ws.bytes(),
                                 stream_, paths_.prefill_gemm, facts_.sms);
        kernels::norm::swiglu_split(static_cast<const __nv_bfloat16*>(gate_dev.data()),
                                    static_cast<const __nv_bfloat16*>(up_dev.data()),
                                    static_cast<__nv_bfloat16*>(gate_dev.data()),
                                    static_cast<std::size_t>(n_patches) * inter,
                                    static_cast<cudaStream_t>(stream_));
        kernels::blas::bf16_gemm(gate_dev.data(), inter, lb + layer_off_.w_down, inter,
                                 xn_dev.data(), d, false, n_patches, d, inter, blas_ws.data(),
                                 blas_ws.bytes(), stream_, paths_.prefill_gemm, facts_.sms);
        kernels::norm::add_inplace(static_cast<__nv_bfloat16*>(x_dev.data()),
                                   static_cast<const __nv_bfloat16*>(xn_dev.data()),
                                   static_cast<std::size_t>(n_patches) * d,
                                   static_cast<cudaStream_t>(stream_));
        streamer_.release_layer(storage_, l, stream_);
    }

    const std::byte* ep_base = streamer_.acquire_epilogue(storage_, cfg_.num_layers, slots[0],
                                                          epilogue_off_, epilogue_bytes_, stream_);
    kernels::norm::rms_norm(static_cast<const __nv_bfloat16*>(x_dev.data()),
                            reinterpret_cast<const float*>(ep_base + epi_off_.pre_mm_norm_w),
                            n_patches, d, cfg_.norm_eps, static_cast<__nv_bfloat16*>(xn_dev.data()),
                            static_cast<cudaStream_t>(stream_));

    const int merge_in = cfg_.spatial_merge * cfg_.spatial_merge * d;
    cuda::DeviceBuffer merged_dev(static_cast<std::size_t>(merged_tokens) * merge_in *
                                  sizeof(uint16_t));
    cuda::DeviceBuffer pm_dev(static_cast<std::size_t>(merged_tokens) * d * sizeof(uint16_t));
    cuda::DeviceBuffer ad1_dev(static_cast<std::size_t>(merged_tokens) * llm_hidden_ *
                               sizeof(uint16_t));
    cuda::DeviceBuffer out_dev(static_cast<std::size_t>(merged_tokens) * llm_hidden_ *
                               sizeof(uint16_t));

    kernels_nc::pixtral_patch_merge_channel_major(xn_dev.data(), merged_dev.data(), grid_h, grid_w,
                                                  d, cfg_.spatial_merge, stream_);
    kernels::blas::bf16_gemm(merged_dev.data(), merge_in, ep_base + epi_off_.patch_merge_w,
                             merge_in, pm_dev.data(), d, false, merged_tokens, d, merge_in,
                             blas_ws.data(), blas_ws.bytes(), stream_, paths_.prefill_gemm,
                             facts_.sms);
    kernels::blas::bf16_gemm(pm_dev.data(), d, ep_base + epi_off_.adapter_in_w, d, ad1_dev.data(),
                             llm_hidden_, false, merged_tokens, llm_hidden_, d, blas_ws.data(),
                             blas_ws.bytes(), stream_, paths_.prefill_gemm, facts_.sms);
    if (cfg_.gelu_tanh) {
        kernels::norm::gelu_tanh(static_cast<__nv_bfloat16*>(ad1_dev.data()),
                                 static_cast<std::size_t>(merged_tokens) * llm_hidden_,
                                 static_cast<cudaStream_t>(stream_));
    } else {
        kernels::norm::gelu_exact(static_cast<__nv_bfloat16*>(ad1_dev.data()),
                                  static_cast<std::size_t>(merged_tokens) * llm_hidden_,
                                  static_cast<cudaStream_t>(stream_));
    }
    kernels::blas::bf16_gemm(ad1_dev.data(), llm_hidden_, ep_base + epi_off_.adapter_out_w,
                             llm_hidden_, out_dev.data(), llm_hidden_, false, merged_tokens,
                             llm_hidden_, llm_hidden_, blas_ws.data(), blas_ws.bytes(), stream_,
                             paths_.prefill_gemm, facts_.sms);
    streamer_.finish_epilogue(storage_, stream_);

    return EncodedVisionImage{
        .patch_embeddings = std::move(out_dev),
        .merged_h = merged_h,
        .merged_w = merged_w,
        .total_tokens = gd.tokens,
    };
}

}  // namespace seppia::models::nemochonk
