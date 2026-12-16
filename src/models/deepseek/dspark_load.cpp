#include "models/deepseek/dspark.h"

#include "core/check.h"
#include "core/checkpoint.h"
#include "core/cuda_check.h"
#include "core/uploader.h"
#include "models/deepseek/name_map.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace seppia::models::deepseek {
namespace {

uint64_t fnv1a_bytes(const void* data, std::size_t n, uint64_t seed = 14695981039346656037ULL) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t h = seed;
    for (std::size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

std::vector<std::byte> read_tensor_host(const checkpoint::Bundle& bundle,
                                        const checkpoint::TensorInfo& entry) {
    return bundle.read_bytes(entry.name);
}

void* upload_raw(std::vector<cuda::DeviceBuffer>& bufs, const void* src, std::size_t bytes,
                 Stream stream) {
    cuda::DeviceBuffer buf(bytes);
    if (bytes > 0) {
        CUDA_CHECK(cudaMemcpyAsync(buf.data(), src, bytes, cudaMemcpyHostToDevice, stream));
    }
    void* ptr = buf.data();
    bufs.push_back(std::move(buf));
    return ptr;
}

const float* upload_f32_tensor(const checkpoint::Bundle& bundle, const std::string& name,
                               std::vector<cuda::DeviceBuffer>& bufs, Stream stream) {
    const checkpoint::TensorInfo* e = bundle.find(name);
    if (e == nullptr) return nullptr;
    const auto f32 = bundle.read_f32(name);
    return static_cast<const float*>(
        upload_raw(bufs, f32.data(), f32.size() * sizeof(float), stream));
}

weights::Dense upload_dense_bf16(const checkpoint::Bundle& bundle, const std::string& name,
                                 std::vector<cuda::DeviceBuffer>& bufs, Stream stream) {
    const checkpoint::TensorInfo* e = bundle.find(name);
    if (e == nullptr) return {};
    auto raw = read_tensor_host(bundle, *e);
    weights::Dense d{};
    d.rows = e->shape.size() >= 1 ? static_cast<int>(e->shape[0]) : 1;
    d.cols = e->shape.size() >= 2 ? static_cast<int>(e->shape[1]) : 1;
    d.format = weights::DenseFormat::bf16;
    if (e->storage == weights::Storage::bf16) {
        d.data = upload_raw(bufs, raw.data(), raw.size(), stream);
    } else if (e->storage == weights::Storage::f32) {
        const std::size_t n = raw.size() / 4;
        std::vector<uint16_t> bf(n);
        for (std::size_t i = 0; i < n; ++i) {
            uint32_t u = 0;
            std::memcpy(&u, raw.data() + i * 4, 4);
            bf[i] = static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
        }
        d.data = upload_raw(bufs, bf.data(), bf.size() * 2, stream);
    }
    return d;
}

void* upload_pruned_rows_raw(const std::byte* src, std::size_t row_bytes,
                             std::span<const int32_t> active_ids,
                             std::vector<cuda::DeviceBuffer>& bufs, Stream stream) {
    std::vector<std::byte> packed(active_ids.size() * row_bytes);
    for (std::size_t i = 0; i < active_ids.size(); ++i) {
        std::memcpy(packed.data() + i * row_bytes,
                    src + static_cast<std::size_t>(active_ids[i]) * row_bytes, row_bytes);
    }
    return upload_raw(bufs, packed.data(), packed.size(), stream);
}

}  // namespace

std::vector<int32_t> load_expert_profile(const std::filesystem::path& path, int max_experts,
                                         int max_active, uint64_t& out_hash) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::invalid_argument("deepseek::load_expert_profile: cannot open " + path.string());
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    const std::string text = ss.str();
    out_hash = fnv1a_bytes(text.data(), text.size());

    std::vector<int32_t> ids;
    const auto trimmed_pos = text.find_first_not_of(" \t\r\n");
    if (trimmed_pos != std::string::npos && (text[trimmed_pos] == '[' || text[trimmed_pos] == '{')) {
        auto j = nlohmann::json::parse(text);
        const auto& arr = j.is_object() && j.contains("experts") ? j.at("experts") : j;
        if (!arr.is_array()) {
            throw std::invalid_argument("deepseek::load_expert_profile: expected JSON array");
        }
        for (const auto& item : arr) {
            if (!item.is_number_integer()) {
                throw std::invalid_argument("deepseek::load_expert_profile: non-integer expert id");
            }
            ids.push_back(item.get<int32_t>());
        }
    } else {
        std::string cleaned = text;
        std::replace(cleaned.begin(), cleaned.end(), ',', ' ');
        std::istringstream is(cleaned);
        int32_t id = 0;
        while (is >> id) ids.push_back(id);
    }

    std::set<int32_t> seen;
    for (int32_t id : ids) {
        if (id < 0 || id >= max_experts) {
            throw std::invalid_argument("deepseek::load_expert_profile: expert id out of range");
        }
        if (!seen.insert(id).second) {
            throw std::invalid_argument("deepseek::load_expert_profile: duplicate expert id");
        }
    }
    if (max_active > 0) {
        if (static_cast<int>(ids.size()) < max_active) {
            throw std::invalid_argument(
                "deepseek::load_expert_profile: profile has fewer experts than max_active");
        }
        ids.resize(static_cast<std::size_t>(max_active));
    }
    if (ids.empty()) {
        throw std::invalid_argument("deepseek::load_expert_profile: empty profile");
    }
    return ids;
}

std::unique_ptr<DSparkWeights> load_dspark_weights(const std::filesystem::path& weights_path,
                                                   const ModelConfig& cfg,
                                                   const draft::Settings& settings,
                                                   const gpu::Facts& /*facts*/, Stream stream) {
    checkpoint::Bundle bundle(weights_path);
    auto out = std::make_unique<DSparkWeights>();
    out->num_layers =
        cfg.num_nextn_predict_layers > 0 ? cfg.num_nextn_predict_layers : k_mtp_layers;
    out->hidden = cfg.hidden > 0 ? cfg.hidden : k_hidden_dim;
    out->vocab = cfg.vocab_size > 0 ? cfg.vocab_size : k_vocab_size;
    out->experts = k_mtp_experts;
    out->top_k = k_mtp_top_k;
    out->head_dim = cfg.head_dim > 0 ? cfg.head_dim : k_head_dim;
    out->q_heads = cfg.q_heads > 0 ? cfg.q_heads : k_q_heads;
    out->q_lora_rank = cfg.q_lora_rank > 0 ? cfg.q_lora_rank : k_q_lora_rank;
    out->o_lora_rank = cfg.o_lora_rank > 0 ? cfg.o_lora_rank : k_o_lora_rank;
    out->o_groups = cfg.o_groups > 0 ? cfg.o_groups : k_o_groups;
    out->hc_count = cfg.hc_count > 0 ? cfg.hc_count : k_hc_count;
    out->rms_eps = cfg.rms_norm_eps > 0.0f ? cfg.rms_norm_eps : k_rms_norm_eps;
    out->swiglu_limit = cfg.swiglu_limit > 0.0f ? cfg.swiglu_limit : k_swiglu_limit;
    out->routed_scaling_factor =
        cfg.routed_scaling_factor > 0.0f ? cfg.routed_scaling_factor : k_routed_scaling_factor;

    if (const auto* gw = bundle.find("mtp.0.mlp.gate.weight")) {
        if (!gw->shape.empty() && gw->shape[0] > 0) {
            out->experts = static_cast<int>(gw->shape[0]);
        }
    }

    if (settings.max_active_experts > 0) {
        SEPPIA_CHECK(settings.max_active_experts >= out->top_k &&
                         settings.max_active_experts <= out->experts,
                     "deepseek::load_dspark_weights: max_active_experts out of range");
        if (settings.expert_profile_path.has_value()) {
            out->active_expert_ids =
                load_expert_profile(*settings.expert_profile_path, out->experts,
                                    settings.max_active_experts, out->profile_hash);
        } else {
            out->active_expert_ids.resize(static_cast<std::size_t>(settings.max_active_experts));
            for (int i = 0; i < settings.max_active_experts; ++i) {
                out->active_expert_ids[static_cast<std::size_t>(i)] = i;
            }
        }
        out->active_experts = settings.max_active_experts;
    } else {
        out->active_experts = out->experts;
    }

    out->main_proj = upload_dense_bf16(bundle, "mtp.main_proj.weight", out->gpu_bufs, stream);
    out->main_norm = upload_f32_tensor(bundle, "mtp.main_norm.weight", out->gpu_bufs, stream);
    out->final_norm = upload_f32_tensor(bundle, "mtp.norm.weight", out->gpu_bufs, stream);
    out->markov_w1 = upload_dense_bf16(bundle, "mtp.markov_w1.weight", out->gpu_bufs, stream);
    out->markov_w2 = upload_dense_bf16(bundle, "mtp.markov_w2.weight", out->gpu_bufs, stream);
    if (out->markov_w1.cols > 0) out->markov_rank = out->markov_w1.cols;
    const auto conf_dense = upload_dense_bf16(bundle, "mtp.conf_proj.weight", out->gpu_bufs, stream);
    out->conf_proj = static_cast<const __nv_bfloat16*>(conf_dense.data);

    out->layers.resize(static_cast<std::size_t>(out->num_layers));
    for (int l = 0; l < out->num_layers; ++l) {
        LayerWeights& lw = out->layers[static_cast<std::size_t>(l)];
        const std::string p = "mtp." + std::to_string(l) + ".";
        lw.hc_attn_fn = upload_dense_bf16(bundle, p + "hc_attn.fn.weight", out->gpu_bufs, stream);
        lw.hc_attn_bias = upload_f32_tensor(bundle, p + "hc_attn.bias", out->gpu_bufs, stream);
        lw.hc_attn_scale = upload_f32_tensor(bundle, p + "hc_attn.scale", out->gpu_bufs, stream);
        lw.hc_ffn_fn = upload_dense_bf16(bundle, p + "hc_ffn.fn.weight", out->gpu_bufs, stream);
        lw.hc_ffn_bias = upload_f32_tensor(bundle, p + "hc_ffn.bias", out->gpu_bufs, stream);
        lw.hc_ffn_scale = upload_f32_tensor(bundle, p + "hc_ffn.scale", out->gpu_bufs, stream);
        lw.input_norm = upload_f32_tensor(bundle, p + "input_layernorm.weight", out->gpu_bufs, stream);
        lw.post_attn_norm =
            upload_f32_tensor(bundle, p + "post_attention_layernorm.weight", out->gpu_bufs, stream);
        lw.wq_a = upload_dense_bf16(bundle, p + "self_attn.wq_a.weight", out->gpu_bufs, stream);
        lw.q_norm = upload_f32_tensor(bundle, p + "self_attn.q_norm.weight", out->gpu_bufs, stream);
        lw.wq_b = upload_dense_bf16(bundle, p + "self_attn.wq_b.weight", out->gpu_bufs, stream);
        lw.wkv_a = upload_dense_bf16(bundle, p + "self_attn.wkv_a.weight", out->gpu_bufs, stream);
        lw.kv_norm = upload_f32_tensor(bundle, p + "self_attn.kv_norm.weight", out->gpu_bufs, stream);
        lw.wo_a = upload_dense_bf16(bundle, p + "self_attn.wo_a.weight", out->gpu_bufs, stream);
        lw.wo_b = upload_dense_bf16(bundle, p + "self_attn.wo_b.weight", out->gpu_bufs, stream);
        lw.attn_sink = upload_f32_tensor(bundle, p + "self_attn.attn_sink", out->gpu_bufs, stream);

        if (const auto* gw = bundle.find(p + "mlp.gate.weight")) {
            auto raw = read_tensor_host(bundle, *gw);
            const std::size_t row_bytes = raw.size() / static_cast<std::size_t>(out->experts);
            if (!out->active_expert_ids.empty()) {
                lw.router_w = upload_pruned_rows_raw(raw.data(), row_bytes, out->active_expert_ids,
                                                     out->gpu_bufs, stream);
            } else {
                lw.router_w = upload_raw(out->gpu_bufs, raw.data(), raw.size(), stream);
            }
        }
        if (const auto* gb = bundle.find(p + "mlp.gate.e_score_correction_bias")) {
            auto raw = read_tensor_host(bundle, *gb);
            if (!out->active_expert_ids.empty()) {
                lw.router_bias = static_cast<const float*>(upload_pruned_rows_raw(
                    raw.data(), sizeof(float), out->active_expert_ids, out->gpu_bufs, stream));
            } else {
                lw.router_bias = static_cast<const float*>(
                    upload_raw(out->gpu_bufs, raw.data(), raw.size(), stream));
            }
        }
        if (const auto* w13 = bundle.find(p + "mlp.experts.w13.weight")) {
            auto raw = read_tensor_host(bundle, *w13);
            const std::size_t exp_bytes = raw.size() / static_cast<std::size_t>(out->experts);
            lw.experts.w13_format = weights::ExpertFormat::bf16;
            lw.experts.gate_up = weights::GateUpLayout::split;
            lw.experts.w13 = !out->active_expert_ids.empty()
                                 ? upload_pruned_rows_raw(raw.data(), exp_bytes,
                                                          out->active_expert_ids, out->gpu_bufs,
                                                          stream)
                                 : upload_raw(out->gpu_bufs, raw.data(), raw.size(), stream);
        }
        if (const auto* w2 = bundle.find(p + "mlp.experts.w2.weight")) {
            auto raw = read_tensor_host(bundle, *w2);
            const std::size_t exp_bytes = raw.size() / static_cast<std::size_t>(out->experts);
            lw.experts.w2_format = weights::ExpertFormat::bf16;
            lw.experts.w2 = !out->active_expert_ids.empty()
                                ? upload_pruned_rows_raw(raw.data(), exp_bytes,
                                                         out->active_expert_ids, out->gpu_bufs,
                                                         stream)
                                : upload_raw(out->gpu_bufs, raw.data(), raw.size(), stream);
        }
    }

    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](uint64_t v) {
        h ^= v;
        h *= 1099511628211ULL;
    };
    mix(static_cast<uint64_t>(out->num_layers));
    mix(static_cast<uint64_t>(out->active_experts));
    mix(static_cast<uint64_t>(out->top_k));
    mix(out->profile_hash);
    for (int32_t id : out->active_expert_ids) mix(static_cast<uint64_t>(id));
    out->weights_hash = h;

    cuda::sync_setup(stream);
    return out;
}

}  // namespace seppia::models::deepseek
