#include "core/os.h"
#include "models/inkling2/vision.h"

#include "core/cuda_check.h"
#include "core/bump.h"
#include "core/check.h"
#include "core/checkpoint.h"
#include "core/math.h"
#include "models/inkling2/arch.h"
#include "nn/ctx.h"
#include "nn/norm.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace seppia::models::inkling2 {
namespace {

namespace vk = kernels::vision;
namespace vh = vision_host;

constexpr const char* k_log_pfx = "vision weights";

void pack_mat(const checkpoint::Bundle& b, std::initializer_list<std::string_view> names,
              std::size_t rows, std::size_t cols, gpu::VisionFormat fmt, std::byte* dst_w,
              float* dst_scale) {
    vh::pack_matrix(b, names, rows, cols, rows, cols, fmt, dst_w, dst_scale, nullptr, nullptr,
                    k_log_pfx);
}

void plan_weight_offsets(VisionWeights& w) noexcept {
    const bool has_scales = (w.format != gpu::VisionFormat::bf16);
    constexpr std::size_t k_h = vk::k_hidden;

    {
        Bump b = Bump::measure();
        w.prologue.patch_w = vh::alloc_off(b, k_h * vk::k_patch_dim * sizeof(uint16_t));
        w.prologue.pos = vh::alloc_off(
            b, static_cast<std::size_t>(vk::k_pos_grid) * vk::k_pos_grid * k_h * sizeof(float));
        w.prologue.cls = vh::alloc_off(b, k_h * sizeof(float));
        w.prologue.ln_pre_w = vh::alloc_off(b, k_h * sizeof(float));
        w.prologue.ln_pre_b = vh::alloc_off(b, k_h * sizeof(float));
        w.prologue_bytes = b.used_bytes(vh::k_align_bytes);
    }
    {
        Bump b = Bump::measure();
        auto f32 = [&](std::size_t n) { return vh::alloc_off(b, n * sizeof(float)); };
        auto mat = [&](std::size_t rows, std::size_t cols) {
            return vh::alloc_off(b, vh::matrix_bytes(rows, cols, w.format));
        };
        w.layer.ln1_w = f32(k_h);
        w.layer.ln1_b = f32(k_h);
        w.layer.ln2_w = f32(k_h);
        w.layer.ln2_b = f32(k_h);
        w.layer.ls1 = f32(k_h);
        w.layer.ls2 = f32(k_h);
        w.layer.bqkv = f32(3 * k_h);
        w.layer.bo = f32(k_h);
        w.layer.bfc = f32(vk::k_mlp_dim);
        w.layer.bproj = f32(k_h);
        w.layer.wqkv = mat(3 * k_h, k_h);
        w.layer.wo = mat(k_h, k_h);
        w.layer.fc = mat(vk::k_mlp_dim, k_h);
        w.layer.proj = mat(k_h, vk::k_mlp_dim);
        if (has_scales) {
            constexpr std::size_t k_gh = k_h / vk::k_weight_group;
            constexpr std::size_t k_gm = vk::k_mlp_dim / vk::k_weight_group;
            w.layer.wqkv_scale = f32(3 * k_h * k_gh);
            w.layer.wo_scale = f32(k_h * k_gh);
            w.layer.fc_scale = f32(vk::k_mlp_dim * k_gh);
            w.layer.proj_scale = f32(k_h * k_gm);
        }
        w.layer_stride_bytes = b.used_bytes(vh::k_align_bytes);
    }
    {
        Bump b = Bump::measure();
        w.epilogue.proj_in =
            vh::alloc_off(b, vh::matrix_bytes(vk::k_merged, vk::k_merged, w.format));
        w.epilogue.proj_out =
            vh::alloc_off(b, vh::matrix_bytes(k_hidden, vk::k_merged, w.format));
        if (has_scales) {
            constexpr std::size_t k_gm = vk::k_merged / vk::k_weight_group;
            w.epilogue.proj_in_scale =
                vh::alloc_off(b, std::size_t(vk::k_merged) * k_gm * sizeof(float));
            w.epilogue.proj_out_scale =
                vh::alloc_off(b, std::size_t(k_hidden) * k_gm * sizeof(float));
        }
        w.epilogue_bytes = b.used_bytes(vh::k_align_bytes);
    }

    w.prologue_off = 0;
    w.layers_off = w.prologue_bytes;
    w.epilogue_off = w.layers_off + static_cast<std::size_t>(vk::k_layers) * w.layer_stride_bytes;
    w.host_bytes = w.epilogue_off + w.epilogue_bytes;
}

VisionWeights load_vision_weights(const std::filesystem::path& path, gpu::VisionFormat fmt) {
    SEPPIA_CHECK(fmt != gpu::VisionFormat::auto_pick,
                 "load_vision_weights: format must be resolved before loading");
    if (fmt == gpu::VisionFormat::int4 || fmt == gpu::VisionFormat::mxfp8 ||
        fmt == gpu::VisionFormat::nvfp4) {
        throw std::invalid_argument(
            "inkling2 vision does not support int4/mxfp8/nvfp4; use int8, fp8, or bf16");
    }
    const checkpoint::Bundle bundle(path);
    if (vh::find_first(bundle, {"model.visual.proj_out.weight", "mm.proj_out.weight",
                                "mm.2.weight"}) == nullptr) {
        throw std::runtime_error("vision weights: no vision tower in " + os::path_utf8(path));
    }

    constexpr std::size_t k_h = vk::k_hidden;
    VisionWeights w{};
    w.format = fmt;
    plan_weight_offsets(w);
    SEPPIA_CHECK(w.prologue_bytes <= w.layer_stride_bytes,
                 "vision weights: prologue exceeds layer staging slot");

    std::byte* base =
        w.storage.alloc_host(w.host_bytes, "inkling2 vision: host weights fell back to pageable");

    for (int i = 0; i < vk::k_rope_freqs; ++i) {
        w.inv_freq[static_cast<std::size_t>(i)] =
            1.0f / std::pow(10000.0f, static_cast<float>(2 * i) /
                                          static_cast<float>(2 * vk::k_rope_freqs));
    }

    auto read_vec = [&](std::initializer_list<std::string_view> names, std::size_t n) {
        return vh::read_f32(bundle, names, n, k_log_pfx);
    };
    auto put_vec = [&](std::byte* dst, std::size_t off,
                       std::initializer_list<std::string_view> names, std::size_t n) {
        vh::copy_f32_padded(dst, off, read_vec(names, n), n);
    };

    std::byte* pro_base = base + w.prologue_off;
    pack_mat(bundle,
             {"model.visual.backbone.embeddings.patch_embedding.weight", "v.patch_embd.weight"},
             k_h, vk::k_patch_dim, gpu::VisionFormat::bf16, pro_base + w.prologue.patch_w, nullptr);
    put_vec(pro_base, w.prologue.pos,
            {"model.visual.backbone.embeddings.position_embedding", "v.position_embd.weight",
             "v.position_embd"},
            static_cast<std::size_t>(vk::k_pos_grid) * vk::k_pos_grid * k_h);
    std::vector<float> cls =
        read_vec({"model.visual.backbone.embeddings.class_embedding", "v.class_embd"}, k_h);
    const std::vector<float> cls_pos = read_vec(
        {"model.visual.backbone.embeddings.cls_position_embedding", "v.cls_position_embd"}, k_h);
    for (std::size_t c = 0; c < k_h; ++c) cls[c] += cls_pos[c];
    vh::copy_f32_padded(pro_base, w.prologue.cls, cls, k_h);
    put_vec(pro_base, w.prologue.ln_pre_w,
            {"model.visual.backbone.ln_pre.weight", "v.pre_ln.weight"}, k_h);
    put_vec(pro_base, w.prologue.ln_pre_b,
            {"model.visual.backbone.ln_pre.bias", "v.pre_ln.bias"}, k_h);

    const bool has_scales = (w.format != gpu::VisionFormat::bf16);
    const std::size_t eb = (w.format == gpu::VisionFormat::bf16) ? sizeof(uint16_t) : 1;

    auto load_layer = [&](int i) {
        std::byte* lb = base + w.layers_off + static_cast<std::size_t>(i) * w.layer_stride_bytes;
        const std::string sp = "model.visual.backbone.layers." + std::to_string(i) + ".";
        const std::string gp = "v.blk." + std::to_string(i) + ".";
        auto sc_ptr = [&](std::size_t off) -> float* {
            return has_scales ? reinterpret_cast<float*>(lb + off) : nullptr;
        };

        put_vec(lb, w.layer.ln1_w, {sp + "ln_1.weight", gp + "ln1.weight"}, k_h);
        put_vec(lb, w.layer.ln1_b, {sp + "ln_1.bias", gp + "ln1.bias"}, k_h);
        put_vec(lb, w.layer.ln2_w, {sp + "ln_2.weight", gp + "ln2.weight"}, k_h);
        put_vec(lb, w.layer.ln2_b, {sp + "ln_2.bias", gp + "ln2.bias"}, k_h);
        put_vec(lb, w.layer.ls1, {sp + "ls_1.gamma", gp + "ls1.gamma", gp + "ls_1.gamma"}, k_h);
        put_vec(lb, w.layer.ls2, {sp + "ls_2.gamma", gp + "ls2.gamma", gp + "ls_2.gamma"}, k_h);

        std::vector<float> bqkv;
        bqkv.reserve(3 * k_h);
        const std::array<std::pair<const char*, const char*>, 3> qkv_names = {
            std::pair{"q_proj", "attn_q"},
            std::pair{"k_proj", "attn_k"},
            std::pair{"v_proj", "attn_v"},
        };
        float* wqkv_s = sc_ptr(w.layer.wqkv_scale);
        for (int part = 0; part < 3; ++part) {
            const auto [sn, gn] = qkv_names[static_cast<std::size_t>(part)];
            pack_mat(bundle, {sp + "self_attn." + sn + ".weight", gp + gn + ".weight"}, k_h, k_h,
                     w.format, lb + w.layer.wqkv + static_cast<std::size_t>(part) * k_h * k_h * eb,
                     wqkv_s ? wqkv_s + static_cast<std::size_t>(part) * k_h *
                                           (k_h / vk::k_weight_group)
                            : nullptr);
            const std::vector<float> b =
                read_vec({sp + "self_attn." + sn + ".bias", gp + gn + ".bias"}, k_h);
            bqkv.insert(bqkv.end(), b.begin(), b.end());
        }
        vh::copy_f32_padded(lb, w.layer.bqkv, bqkv, 3 * k_h);

        pack_mat(bundle, {sp + "self_attn.out_proj.weight", gp + "attn_out.weight"}, k_h, k_h,
                 w.format, lb + w.layer.wo, sc_ptr(w.layer.wo_scale));
        put_vec(lb, w.layer.bo, {sp + "self_attn.out_proj.bias", gp + "attn_out.bias"}, k_h);
        pack_mat(bundle, {sp + "mlp.c_fc.weight", gp + "ffn_up.weight"}, vk::k_mlp_dim, k_h,
                 w.format, lb + w.layer.fc, sc_ptr(w.layer.fc_scale));
        put_vec(lb, w.layer.bfc, {sp + "mlp.c_fc.bias", gp + "ffn_up.bias"}, vk::k_mlp_dim);
        pack_mat(bundle, {sp + "mlp.c_proj.weight", gp + "ffn_down.weight"}, k_h, vk::k_mlp_dim,
                 w.format, lb + w.layer.proj, sc_ptr(w.layer.proj_scale));
        put_vec(lb, w.layer.bproj, {sp + "mlp.c_proj.bias", gp + "ffn_down.bias"}, k_h);
    };

    auto load_epilogue = [&]() {
        std::byte* eb_ptr = base + w.epilogue_off;
        pack_mat(bundle, {"model.visual.proj_in.weight", "mm.proj_in.weight", "mm.0.weight"},
                 vk::k_merged, vk::k_merged, w.format, eb_ptr + w.epilogue.proj_in,
                 has_scales ? reinterpret_cast<float*>(eb_ptr + w.epilogue.proj_in_scale)
                            : nullptr);
        pack_mat(bundle, {"model.visual.proj_out.weight", "mm.proj_out.weight", "mm.2.weight"},
                 k_hidden, vk::k_merged, w.format, eb_ptr + w.epilogue.proj_out,
                 has_scales ? reinterpret_cast<float*>(eb_ptr + w.epilogue.proj_out_scale)
                            : nullptr);
    };

    vh::run_parallel_load(vk::k_layers, load_layer, load_epilogue);
    return w;
}

}

bool has_vision_weights(const std::filesystem::path& path) {
    if (path.empty() || !std::filesystem::exists(path)) return false;
    const checkpoint::Bundle b(path);
    return vh::find_first(b, {"model.visual.proj_out.weight", "mm.proj_out.weight",
                              "mm.2.weight"}) != nullptr;
}

VisionEncoder::VisionEncoder(const std::filesystem::path& path, const gpu::Facts& facts,
                             const gpu::Paths& paths, gpu::VisionFormat fmt, Stream stream)
    : stream_(stream),
      facts_(facts),
      paths_(paths),
      weights_(load_vision_weights(
          path, fmt == gpu::VisionFormat::auto_pick ? gpu::VisionFormat::int8 : fmt)) {}

cuda::DeviceBuffer VisionEncoder::encode(const uint8_t* rgb, int height_px, int width_px) {
    SEPPIA_CHECK(rgb != nullptr && height_px > 0 && width_px > 0,
                 "VisionEncoder::encode: invalid image");
    const VisionWeights& w = weights_;
    const int rows = math::ceil_div(height_px, vk::k_tile_px);
    const int cols = math::ceil_div(width_px, vk::k_tile_px);
    const int n_tiles = rows * cols;
    const int seq_valid = 4 * n_tiles + 1;
    const int sp = math::align_up(seq_valid, 64);
    const int tiles_padded = padded_tokens(n_tiles);
    const int ck = std::min(std::max(sp, tiles_padded), vk::k_token_chunk);
    const bool has_scales = (w.format != gpu::VisionFormat::bf16);
    const std::size_t stage_bytes =
        std::max(std::size_t{2} * w.layer_stride_bytes, w.epilogue_bytes);

    cuda::DeviceBuffer out(static_cast<std::size_t>(tiles_padded) * k_hidden * sizeof(uint16_t));

    auto run_pass = [&](nn::Ctx& c) {
        auto inv_freq = c.alloc<float>(1, vk::k_rope_freqs);
        auto h = c.alloc<float>(sp, vk::k_hidden);
        auto stage = c.alloc_ws(stage_bytes);
        auto blas_ws = c.alloc_ws(vh::k_blas_ws_bytes);
        auto gemm_f32 = c.alloc<float>(
            1, static_cast<int>(std::max(static_cast<std::size_t>(ck) * vk::k_mlp_dim,
                                         static_cast<std::size_t>(sp) * vk::k_hidden)));
        auto w_bf16 = has_scales ? c.alloc<uint16_t>(vk::k_mlp_dim, vk::k_hidden)
                                 : nn::Tensor<uint16_t>{};

        auto* stage_base = static_cast<std::byte*>(stage.data);
        std::byte* slots[2] = {stage_base, stage_base + w.layer_stride_bytes};

        vk::BlasScratch blas{};
        blas.workspace = blas_ws.data;
        blas.workspace_bytes = blas_ws.bytes;
        blas.gemm_path = paths_.prefill_gemm;
        blas.sms = facts_.sms;

        {
            auto pro = c.scope();
            auto pixels = c.alloc<uint8_t>(height_px, width_px * 3);
            auto patch_buf = c.alloc<uint16_t>(sp, vk::k_patch_dim);
            if (!c.is_measuring()) {
                CUDA_CHECK(cudaMemcpyAsync(inv_freq.data, w.inv_freq.data(),
                                           w.inv_freq.size() * sizeof(float),
                                           cudaMemcpyHostToDevice, c.stream));
                CUDA_CHECK(cudaMemcpyAsync(pixels.data, rgb,
                                           static_cast<std::size_t>(height_px) * width_px * 3,
                                           cudaMemcpyHostToDevice, c.stream));
                streamer_.begin_prologue_and_layer0(w.storage, slots[1], slots[0], w.prologue_off,
                                                    w.prologue_bytes, w.layers_off,
                                                    w.layer_stride_bytes, c.stream);

                const auto* patch_w =
                    reinterpret_cast<const uint16_t*>(slots[1] + w.prologue.patch_w);
                const auto* pos = reinterpret_cast<const float*>(slots[1] + w.prologue.pos);
                const auto* cls = reinterpret_cast<const float*>(slots[1] + w.prologue.cls);
                const auto* ln_pre_w =
                    reinterpret_cast<const float*>(slots[1] + w.prologue.ln_pre_w);
                const auto* ln_pre_b =
                    reinterpret_cast<const float*>(slots[1] + w.prologue.ln_pre_b);

                vk::patchify(pixels.data, height_px, width_px, rows, cols, patch_buf.data, sp,
                             c.stream);
                vk::gemm_bf16(patch_buf.data, vk::k_patch_dim, patch_w, vk::k_patch_dim,
                              gemm_f32.data, vk::k_hidden, true, sp, vk::k_hidden, vk::k_patch_dim,
                              blas, c.stream);
                vk::embed_assemble(gemm_f32.data, pos, cls, rows, cols, h.data, sp, c.stream);
                nn::LayerNorm<float, float> ln_pre{ln_pre_w, ln_pre_b, vk::k_ln_eps};
                ln_pre.forward(c, h, h);
                streamer_.finish_prologue(w.storage, c.stream);
            }
        }

        {
            auto layers_scope = c.scope();
            auto xb_bf16 = c.alloc<uint16_t>(ck, vk::k_hidden);
            auto qkv = c.alloc<uint16_t>(3 * vk::k_heads * sp, vk::k_head_dim);
            auto act_bf16 = c.alloc<uint16_t>(ck, vk::k_mlp_dim);
            if (!c.is_measuring()) {
                uint16_t* q = qkv.data;
                uint16_t* k = q + static_cast<std::size_t>(vk::k_heads) * sp * vk::k_head_dim;
                uint16_t* v = k + static_cast<std::size_t>(vk::k_heads) * sp * vk::k_head_dim;

                for (int i = 0; i < vk::k_layers; ++i) {
                    const std::byte* lb =
                        streamer_.acquire_layer(w.storage, i, vk::k_layers, slots, w.layers_off,
                                                w.layer_stride_bytes, c.stream);
                    auto sc = [&](std::size_t off) -> const float* {
                        return has_scales ? reinterpret_cast<const float*>(lb + off) : nullptr;
                    };
                    vk::AttentionWeights aw{
                        reinterpret_cast<const float*>(lb + w.layer.ln1_w),
                        reinterpret_cast<const float*>(lb + w.layer.ln1_b),
                        lb + w.layer.wqkv,
                        sc(w.layer.wqkv_scale),
                        reinterpret_cast<const float*>(lb + w.layer.bqkv),
                        lb + w.layer.wo,
                        sc(w.layer.wo_scale),
                        reinterpret_cast<const float*>(lb + w.layer.bo),
                        reinterpret_cast<const float*>(lb + w.layer.ls1),
                        inv_freq.data,
                    };
                    vk::AttentionScratch as{xb_bf16.data, w_bf16.data, gemm_f32.data, q, k, v};
                    vk::attention_block(h.data, rows, cols, sp, w.format, aw, as, blas, c.stream);

                    vk::MlpWeights mw{
                        reinterpret_cast<const float*>(lb + w.layer.ln2_w),
                        reinterpret_cast<const float*>(lb + w.layer.ln2_b),
                        lb + w.layer.fc,
                        sc(w.layer.fc_scale),
                        reinterpret_cast<const float*>(lb + w.layer.bfc),
                        lb + w.layer.proj,
                        sc(w.layer.proj_scale),
                        reinterpret_cast<const float*>(lb + w.layer.bproj),
                        reinterpret_cast<const float*>(lb + w.layer.ls2),
                    };
                    vk::MlpScratch ms{xb_bf16.data, w_bf16.data, gemm_f32.data, act_bf16.data};
                    vk::mlp_block(h.data, sp, w.format, mw, ms, blas, c.stream);

                    streamer_.release_layer(w.storage, i, c.stream);
                }

                const std::byte* eb = streamer_.acquire_epilogue(
                    w.storage, vk::k_layers, stage_base, w.epilogue_off, w.epilogue_bytes,
                    c.stream);
                vk::MergeWeights mgw{
                    eb + w.epilogue.proj_in,
                    has_scales ? reinterpret_cast<const float*>(eb + w.epilogue.proj_in_scale)
                               : nullptr,
                    eb + w.epilogue.proj_out,
                    has_scales ? reinterpret_cast<const float*>(eb + w.epilogue.proj_out_scale)
                               : nullptr,
                };
                vk::MergeScratch mgs{act_bf16.data, w_bf16.data, gemm_f32.data, act_bf16.data};
                vk::merge_project(h.data, n_tiles, tiles_padded, w.format, mgw, mgs,
                                  static_cast<uint16_t*>(out.data()), blas, c.stream);
                streamer_.finish_epilogue(w.storage, c.stream);
            }
        }
    };

    nn::Ctx m = nn::Ctx::measure();
    run_pass(m);
    cuda::DeviceBuffer work(m.total_bytes());
    nn::Ctx c = nn::Ctx::over(work.data(), work.bytes(), stream_);
    run_pass(c);
    cuda::sync_setup(stream_);
    return out;
}

}
