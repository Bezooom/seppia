#include "models/deepseek/load.h"

#include "core/check.h"
#include "core/checkpoint.h"
#include "core/cuda_check.h"
#include "core/log.h"
#include "core/perf.h"
#include "lora/lora.h"
#include "models/deepseek/name_map.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace seppia::models::deepseek {
namespace {

void* alloc_and_upload(LoadedWeights& out, const void* src, std::size_t bytes, Stream stream) {
    if (bytes == 0) return nullptr;
    cuda::DeviceBuffer buf(bytes);
    CUDA_CHECK(cudaMemcpyAsync(buf.data(), src, bytes, cudaMemcpyHostToDevice, stream));
    void* ptr = buf.data();
    out.gpu_bufs.push_back(std::move(buf));
    return ptr;
}

void* alloc_zeroed(LoadedWeights& out, std::size_t bytes, Stream stream) {
    if (bytes == 0) return nullptr;
    cuda::DeviceBuffer buf(bytes);
    CUDA_CHECK(cudaMemsetAsync(buf.data(), 0, bytes, stream));
    void* ptr = buf.data();
    out.gpu_bufs.push_back(std::move(buf));
    return ptr;
}

std::size_t tensor_numel(const checkpoint::TensorInfo& ti) noexcept {
    std::size_t n = 1;
    for (int64_t d : ti.shape) n *= static_cast<std::size_t>(d > 0 ? d : 0);
    return n;
}

std::vector<float> read_tensor_f32(const checkpoint::Bundle& b, const std::string& name,
                                   std::size_t expected_elems) {
    const checkpoint::TensorInfo* ti = b.find(name);
    if (ti == nullptr) return {};
    const auto src = b.read_f32(name);
    std::vector<float> vals(expected_elems, 0.0f);
    const std::size_t n = std::min(expected_elems, src.size());
    std::memcpy(vals.data(), src.data(), n * sizeof(float));
    return vals;
}

const float* load_f32_vec(LoadedWeights& out, const checkpoint::Bundle& b, const TensorSlot& slot,
                          std::size_t count, float default_val, Stream stream) {
    if (slot.weight.empty()) {
        std::vector<float> fill(count, default_val);
        return static_cast<const float*>(
            alloc_and_upload(out, fill.data(), count * sizeof(float), stream));
    }
    const auto vals = read_tensor_f32(b, slot.weight, count);
    if (vals.empty()) {
        std::vector<float> fill(count, default_val);
        return static_cast<const float*>(
            alloc_and_upload(out, fill.data(), count * sizeof(float), stream));
    }
    return static_cast<const float*>(
        alloc_and_upload(out, vals.data(), count * sizeof(float), stream));
}

const float* load_hc_scale(LoadedWeights& out, const checkpoint::Bundle& b, const TensorSlot& slot,
                           int hc, float default_val, Stream stream) {
    const std::size_t hc_rows = static_cast<std::size_t>(2 * hc + hc * hc);
    std::vector<float> vals(hc_rows, default_val);
    if (!slot.weight.empty() && b.find(slot.weight) != nullptr) {
        const auto src = b.read_f32(slot.weight);
        if (src.size() == 3u) {
            for (int i = 0; i < hc; ++i) vals[static_cast<std::size_t>(i)] = src[0];
            for (int i = 0; i < hc; ++i) vals[static_cast<std::size_t>(hc + i)] = src[1];
            for (int i = 0; i < hc * hc; ++i) vals[static_cast<std::size_t>(2 * hc + i)] = src[2];
        } else if (!src.empty()) {
            const std::size_t n = std::min(hc_rows, src.size());
            std::memcpy(vals.data(), src.data(), n * sizeof(float));
        }
    }
    return static_cast<const float*>(
        alloc_and_upload(out, vals.data(), hc_rows * sizeof(float), stream));
}

weights::DenseFormat storage_to_dense_fmt(weights::Storage s, bool has_scale, bool has_factor,
                                          const checkpoint::TensorInfo* scale_ti) noexcept {
    switch (s) {
        case weights::Storage::bf16:
            return weights::DenseFormat::bf16;
        case weights::Storage::fp8_e4m3:
            if (has_scale && scale_ti != nullptr && scale_ti->storage == weights::Storage::u8) {
                return weights::DenseFormat::mxfp8_block32;
            }
            return weights::DenseFormat::fp8;
        case weights::Storage::fp8_e8m0:
            return weights::DenseFormat::mxfp8_block32;
        case weights::Storage::u8:
            if (has_factor) return weights::DenseFormat::nvfp4;
            return weights::DenseFormat::fp8;
        case weights::Storage::q4_0:
            return weights::DenseFormat::q4_0;
        case weights::Storage::q5_0:
            return weights::DenseFormat::q5_0;
        case weights::Storage::q8_0:
            return weights::DenseFormat::q8_0;
        case weights::Storage::q2_k:
            return weights::DenseFormat::q2_k;
        case weights::Storage::q3_k:
            return weights::DenseFormat::q3_k;
        case weights::Storage::q4_k:
            return weights::DenseFormat::q4_k;
        case weights::Storage::q5_k:
            return weights::DenseFormat::q5_k;
        case weights::Storage::q6_k:
            return weights::DenseFormat::q6_k;
        case weights::Storage::iq4_nl:
            return weights::DenseFormat::iq4_nl;
        case weights::Storage::iq4_xs:
            return weights::DenseFormat::iq4_xs;
        case weights::Storage::mxfp4:
            return weights::DenseFormat::mxfp4;
        default:
            return weights::DenseFormat::bf16;
    }
}

weights::ExpertFormat storage_to_expert_fmt(weights::Storage s, bool has_factor) noexcept {
    switch (s) {
        case weights::Storage::bf16:
            return weights::ExpertFormat::bf16;
        case weights::Storage::u8:
            return has_factor ? weights::ExpertFormat::nvfp4 : weights::ExpertFormat::mxfp4;
        case weights::Storage::mxfp4:
            return weights::ExpertFormat::mxfp4;
        case weights::Storage::fp8_e4m3:
            return weights::ExpertFormat::fp8;
        case weights::Storage::q4_0:
            return weights::ExpertFormat::q4_0;
        case weights::Storage::q5_0:
            return weights::ExpertFormat::q5_0;
        case weights::Storage::q8_0:
            return weights::ExpertFormat::q8_0;
        case weights::Storage::q2_k:
            return weights::ExpertFormat::q2_k;
        case weights::Storage::q3_k:
            return weights::ExpertFormat::q3_k;
        case weights::Storage::q4_k:
            return weights::ExpertFormat::q4_k;
        case weights::Storage::q5_k:
            return weights::ExpertFormat::q5_k;
        case weights::Storage::q6_k:
            return weights::ExpertFormat::q6_k;
        case weights::Storage::iq4_nl:
            return weights::ExpertFormat::iq4_nl;
        case weights::Storage::iq4_xs:
            return weights::ExpertFormat::iq4_xs;
        default:
            return weights::ExpertFormat::bf16;
    }
}

weights::Dense load_dense(LoadedWeights& out, const checkpoint::Bundle& b, const TensorSlot& slot,
                          int rows, int cols, Stream stream, bool allow_missing = false) {
    weights::Dense d{};
    d.rows = rows;
    d.cols = cols;
    d.format = weights::DenseFormat::bf16;
    if (slot.weight.empty()) {
        if (!allow_missing) {
            throw std::runtime_error("deepseek::load: missing required dense tensor");
        }
        d.data = alloc_zeroed(out, static_cast<std::size_t>(rows) * cols * sizeof(uint16_t),
                              stream);
        return d;
    }
    const checkpoint::TensorInfo* ti = b.find(slot.weight);
    SEPPIA_CHECK(ti != nullptr, "deepseek::load: missing tensor in bundle");

    const auto raw = b.read_bytes(ti->name);

    if (ti->storage == weights::Storage::f32 || ti->storage == weights::Storage::f16) {
        const std::size_t n = static_cast<std::size_t>(rows) * cols;
        std::vector<uint16_t> bf(n, 0u);
        const auto f32 = read_tensor_f32(b, slot.weight, n);
        for (std::size_t i = 0; i < n; ++i) {
            const __nv_bfloat16 h = __float2bfloat16_rn(f32[i]);
            std::memcpy(&bf[i], &h, sizeof(uint16_t));
        }
        d.data = alloc_and_upload(out, bf.data(), n * sizeof(uint16_t), stream);
        d.format = weights::DenseFormat::bf16;
        return d;
    }

    const checkpoint::TensorInfo* sc_ti = slot.scale.empty() ? nullptr : b.find(slot.scale);
    const checkpoint::TensorInfo* fac_ti = slot.factor.empty() ? nullptr : b.find(slot.factor);
    d.format = storage_to_dense_fmt(ti->storage, sc_ti != nullptr, fac_ti != nullptr, sc_ti);
    d.data = alloc_and_upload(out, raw.data(), raw.size(), stream);
    if (sc_ti != nullptr) {
        const auto sraw = b.read_bytes(sc_ti->name);
        d.scales = alloc_and_upload(out, sraw.data(), sraw.size(), stream);
    }
    if (fac_ti != nullptr) {
        const auto fvals = read_tensor_f32(b, slot.factor, tensor_numel(*fac_ti));
        if (!fvals.empty()) d.global_scale = fvals[0];
    }
    return d;
}

weights::Expert load_experts(LoadedWeights& out, const checkpoint::Bundle& b,
                             const LayerTensorMap& tm, int experts, int hidden, int inter,
                             Stream stream) {
    weights::Expert ex{};
    ex.gate_up = weights::GateUpLayout::split;
    if (tm.experts_w13_packed.empty() || tm.experts_w2_packed.empty()) {
        ex.w13_format = weights::ExpertFormat::bf16;
        ex.w2_format = weights::ExpertFormat::bf16;
        ex.w13 = alloc_zeroed(
            out, static_cast<std::size_t>(experts) * (2 * inter) * hidden * sizeof(uint16_t),
            stream);
        ex.w2 = alloc_zeroed(
            out, static_cast<std::size_t>(experts) * hidden * inter * sizeof(uint16_t), stream);
        return ex;
    }

    auto upload_packed = [&](const std::string& wname, const std::string& sname,
                             const std::string& fname, int rows_per_e, int cols,
                             weights::ExpertFormat& fmt, const void*& wptr, const void*& sptr,
                             const float*& fptr) {
        const checkpoint::TensorInfo* ti = b.find(wname);
        SEPPIA_CHECK(ti != nullptr, "deepseek::load: missing packed expert tensor");
        const checkpoint::TensorInfo* sti = sname.empty() ? nullptr : b.find(sname);
        const checkpoint::TensorInfo* fti = fname.empty() ? nullptr : b.find(fname);
        const auto raw = b.read_bytes(ti->name);

        if (ti->storage == weights::Storage::u8 && sti != nullptr && fti == nullptr) {
            const auto sraw = b.read_bytes(sti->name);
            const int total_rows = experts * rows_per_e;
            const std::size_t n_blk =
                static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(cols / 32);
            std::vector<uint8_t> ggml(n_blk * 17u);
            repack_mxfp4_hf_to_ggml(
                std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(raw.data()), raw.size()),
                std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(sraw.data()),
                                         sraw.size()),
                ggml, total_rows, cols);
            fmt = weights::ExpertFormat::mxfp4;
            wptr = alloc_and_upload(out, ggml.data(), ggml.size(), stream);
            return;
        }

        fmt = storage_to_expert_fmt(ti->storage, fti != nullptr);
        wptr = alloc_and_upload(out, raw.data(), raw.size(), stream);
        if (sti != nullptr) {
            const auto sraw = b.read_bytes(sti->name);
            sptr = alloc_and_upload(out, sraw.data(), sraw.size(), stream);
        }
        if (fti != nullptr) {
            const auto fv = read_tensor_f32(b, fname, tensor_numel(*fti));
            fptr = static_cast<const float*>(
                alloc_and_upload(out, fv.data(), fv.size() * sizeof(float), stream));
        }
    };

    upload_packed(tm.experts_w13_packed, tm.experts_w13_scale, tm.experts_w13_factor, 2 * inter,
                  hidden, ex.w13_format, ex.w13, ex.w13_scale, ex.w13_factor);
    upload_packed(tm.experts_w2_packed, tm.experts_w2_scale, tm.experts_w2_factor, hidden, inter,
                  ex.w2_format, ex.w2, ex.w2_scale, ex.w2_factor);
    return ex;
}

}  // namespace

void LoadedWeights::sleep_to_ram(Stream stream) {
    if (sleeping) return;
    cuda::sync_setup(stream);
    sleep_backup.clear();
    sleep_backup.resize(gpu_bufs.size());
    for (std::size_t i = 0; i < gpu_bufs.size(); ++i) {
        const std::size_t n = gpu_bufs[i].bytes();
        if (n == 0) continue;
        sleep_backup[i].resize(n);
        CUDA_CHECK(cudaMemcpyAsync(sleep_backup[i].data(), gpu_bufs[i].data(), n,
                                   cudaMemcpyDeviceToHost, stream));
    }
    cuda::sync_download(stream);
    for (auto& b : gpu_bufs) b.reset();
    sleeping = true;
}

void LoadedWeights::wake_from_ram(Stream stream) {
    if (!sleeping) return;
    SEPPIA_CHECK(sleep_backup.size() == gpu_bufs.size(), "deepseek::wake_from_ram: backup mismatch");
    for (std::size_t i = 0; i < gpu_bufs.size(); ++i) {
        const std::size_t n = sleep_backup[i].size();
        if (n == 0) continue;
        gpu_bufs[i] = cuda::DeviceBuffer(n);
        CUDA_CHECK(cudaMemcpyAsync(gpu_bufs[i].data(), sleep_backup[i].data(), n,
                                   cudaMemcpyHostToDevice, stream));
    }
    cuda::sync_setup(stream);
    sleep_backup.clear();
    sleeping = false;
}

std::size_t LoadedWeights::resident_vram_bytes() const noexcept {
    std::size_t total = 0;
    for (const auto& b : gpu_bufs) total += b.bytes();
    return total;
}

std::unique_ptr<LoadedWeights> load_weights(const RuntimeConfig& cfg, const Schedule& sched,
                                            const gpu::Facts&, Stream stream) {
    auto out = std::make_unique<LoadedWeights>();
    out->cfg = cfg.model;
    out->schedule = sched;

    checkpoint::Bundle bundle(cfg.model_path);
    const GlobalTensorMap gm = resolve_global_tensors(bundle);
    const int d = out->cfg.hidden;
    const int v = out->cfg.vocab_size;

    out->embed = load_dense(*out, bundle, gm.embed, v, d, stream, false);
    out->final_norm = load_f32_vec(*out, bundle, gm.final_norm, static_cast<std::size_t>(d), 1.0f,
                                   stream);
    if (gm.lm_head.weight.empty()) {
        out->lm_head = out->embed;
    } else {
        out->lm_head = load_dense(*out, bundle, gm.lm_head, v, d, stream, false);
    }

    out->layers.resize(static_cast<std::size_t>(out->cfg.num_layers));
    int engram_ord = 0;
    for (int l = 0; l < out->cfg.num_layers; ++l) {
        const bool is_kv_src = sched.is_kv_source(l);
        const bool is_eng = sched.is_engram_layer(l);
        const LayerTensorMap tm = resolve_layer_tensors(bundle, l, is_kv_src, is_eng);
        LayerWeights& lw = out->layers[static_cast<std::size_t>(l)];

        const int hc = out->cfg.hc_count;
        const int hc_rows = 2 * hc + hc * hc;
        lw.hc_attn_fn = load_dense(*out, bundle, tm.hc_attn_fn, hc_rows, hc * d, stream, true);
        lw.hc_attn_bias = load_f32_vec(*out, bundle, tm.hc_attn_bias,
                                       static_cast<std::size_t>(hc_rows), 0.0f, stream);
        lw.hc_attn_scale = load_hc_scale(*out, bundle, tm.hc_attn_scale, hc, 0.01f, stream);
        lw.hc_ffn_fn = load_dense(*out, bundle, tm.hc_ffn_fn, hc_rows, hc * d, stream, true);
        lw.hc_ffn_bias = load_f32_vec(*out, bundle, tm.hc_ffn_bias,
                                      static_cast<std::size_t>(hc_rows), 0.0f, stream);
        lw.hc_ffn_scale = load_hc_scale(*out, bundle, tm.hc_ffn_scale, hc, 0.01f, stream);

        lw.input_norm = load_f32_vec(*out, bundle, tm.input_norm, static_cast<std::size_t>(d),
                                     1.0f, stream);
        lw.post_attn_norm = load_f32_vec(*out, bundle, tm.post_attn_norm,
                                         static_cast<std::size_t>(d), 1.0f, stream);

        lw.wq_a = load_dense(*out, bundle, tm.wq_a, out->cfg.q_lora_rank, d, stream, true);
        lw.q_norm = load_f32_vec(*out, bundle, tm.q_norm,
                                 static_cast<std::size_t>(out->cfg.q_lora_rank), 1.0f, stream);
        lw.wq_b = load_dense(*out, bundle, tm.wq_b, out->cfg.q_heads * out->cfg.head_dim,
                             out->cfg.q_lora_rank, stream, true);
        lw.wkv_a = load_dense(*out, bundle, tm.wkv_a, out->cfg.head_dim, d, stream, true);
        lw.kv_norm = load_f32_vec(*out, bundle, tm.kv_norm,
                                  static_cast<std::size_t>(out->cfg.head_dim), 1.0f, stream);
        lw.wo_a = load_dense(*out, bundle, tm.wo_a, out->cfg.o_groups * out->cfg.o_lora_rank,
                             (out->cfg.q_heads * out->cfg.head_dim) / out->cfg.o_groups, stream,
                             true);
        lw.wo_b = load_dense(*out, bundle, tm.wo_b, d, out->cfg.o_groups * out->cfg.o_lora_rank,
                             stream, true);
        if (!tm.attn_sink.weight.empty()) {
            lw.attn_sink = load_f32_vec(*out, bundle, tm.attn_sink,
                                        static_cast<std::size_t>(out->cfg.q_heads), 0.0f, stream);
        }

        if (is_kv_src) {
            lw.compress_gate = load_f32_vec(*out, bundle, tm.compress_gate,
                                            static_cast<std::size_t>(out->cfg.head_dim), 0.0f,
                                            stream);
            lw.compress_norm = load_f32_vec(*out, bundle, tm.compress_norm,
                                            static_cast<std::size_t>(out->cfg.head_dim), 1.0f,
                                            stream);
            lw.indexer_wq =
                load_dense(*out, bundle, tm.indexer_wq,
                           out->cfg.indexer_q_heads * out->cfg.indexer_head_dim,
                           out->cfg.q_lora_rank, stream, true);
            lw.indexer_wk = load_dense(*out, bundle, tm.indexer_wk, out->cfg.indexer_head_dim,
                                       out->cfg.head_dim, stream, true);
            lw.indexer_w_proj = load_dense(*out, bundle, tm.indexer_w_proj,
                                           out->cfg.indexer_q_heads, d, stream, true);
            lw.indexer_k_norm_w = load_f32_vec(*out, bundle, tm.indexer_k_norm_w,
                                               static_cast<std::size_t>(out->cfg.indexer_head_dim),
                                               1.0f, stream);
            lw.indexer_k_norm_b = load_f32_vec(*out, bundle, tm.indexer_k_norm_b,
                                               static_cast<std::size_t>(out->cfg.indexer_head_dim),
                                               0.0f, stream);
        }

        const weights::Dense rw =
            load_dense(*out, bundle, tm.router_w, out->cfg.experts, d, stream, true);
        lw.router_w = rw.data;
        lw.router_bias = load_f32_vec(*out, bundle, tm.router_bias,
                                      static_cast<std::size_t>(out->cfg.experts), 0.0f, stream);
        lw.router_bias_vl =
            tm.router_bias_vl.weight.empty()
                ? lw.router_bias
                : load_f32_vec(*out, bundle, tm.router_bias_vl,
                               static_cast<std::size_t>(out->cfg.experts), 0.0f, stream);
        lw.shared_gate =
            load_dense(*out, bundle, tm.shared_gate, out->cfg.shared_inter_size, d, stream, true);
        lw.shared_up =
            load_dense(*out, bundle, tm.shared_up, out->cfg.shared_inter_size, d, stream, true);
        lw.shared_down =
            load_dense(*out, bundle, tm.shared_down, d, out->cfg.shared_inter_size, stream, true);
        lw.experts = load_experts(*out, bundle, tm, out->cfg.experts, d, out->cfg.inter_size,
                                  stream);

        if (is_eng && !tm.engram_table_shards.empty()) {
            EngramHashConfig hcfg{};
            hcfg.layer_id = l;
            hcfg.vocab_size = out->cfg.vocab_size;
            hcfg.layer_ordinal = engram_ord++;
            const EngramParams ep = EngramParams::build(hcfg);
            lw.has_engram = lw.engram_host.load_from_shards(ep, bundle, tm.engram_table_shards,
                                                            true);
            lw.engram_gpu.wkv = load_dense(*out, bundle, tm.engram_wkv, (hc + 1) * d,
                                           out->cfg.ple_embed_dim, stream, true);
            const auto qn = read_tensor_f32(bundle, tm.engram_q_norm.weight,
                                            static_cast<std::size_t>(hc) * d);
            const auto kn = read_tensor_f32(bundle, tm.engram_k_norm.weight,
                                            static_cast<std::size_t>(hc) * d);
            std::vector<float> wg(static_cast<std::size_t>(hc) * d, 1.0f);
            for (std::size_t i = 0; i < wg.size(); ++i) {
                const float qv = i < qn.size() ? qn[i] : 1.0f;
                const float kv = i < kn.size() ? kn[i] : 1.0f;
                wg[i] = qv * kv;
            }
            lw.engram_gpu.wg_f32 = static_cast<const float*>(
                alloc_and_upload(*out, wg.data(), wg.size() * sizeof(float), stream));
            lw.engram_gpu.hidden = d;
            lw.engram_gpu.hc_count = hc;
            lw.engram_gpu.embed_dim = out->cfg.ple_embed_dim;
            lw.engram_gpu.rms_eps = out->cfg.rms_norm_eps;
        }
    }

    if (!cfg.loras.empty()) {
        std::vector<lora::File> lfiles;
        lfiles.reserve(cfg.loras.size());
        for (const auto& [p, s] : cfg.loras) {
            lfiles.push_back(lora::File{p, s, lora::Apply::fold});
        }
        lora::KeyPolicy policy{};
        policy.expected_arch = "deepseek_v41";
        std::vector<lora::Linear> linears;
        auto stack = lora::open(lfiles, linears, policy);
        out->active_lora_hash = lora::hash_files(14695981039346656037ULL, cfg.loras);
        std::unordered_set<std::string> applied;
        lora::verify_all_applied(stack, lora::Apply::fold, applied, "deepseek::load_weights");
    }

    cuda::sync_setup(stream);
    return out;
}

}  // namespace seppia::models::deepseek
