#include "models/nemochonk/mtp.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/checkpoint.h"
#include "core/convert.h"
#include "core/cuda_check.h"
#include <nlohmann/json.hpp>
#include "core/math.h"
#include "core/perf.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/blas/blas.h"
#include "kernels/dense/dense.h"
#include "kernels/head/head.h"
#include "kernels/head/pruned_unembed.h"
#include "kernels/norm/norm.h"
#include "models/common/weight_helpers.h"
#include "models/nemochonk/kernels.h"
#include "models/nemochonk/load.h"
#include "models/nemochonk/load_host.h"
#include "models/nemochonk/names.h"
#include "models/nemochonk/probe.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace seppia::models::nemochonk {
namespace {

constexpr std::size_t k_align = model::k_align_bytes;

std::string read_small_file(const std::filesystem::path& p) {
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs) return {};
    return std::string(std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>());
}

const checkpoint::TensorInfo* find_any(const checkpoint::Bundle& b,
                                       std::initializer_list<std::string> candidates) noexcept {
    for (const std::string& c : candidates) {
        if (const auto* ti = b.find(c); ti != nullptr) return ti;
    }
    return nullptr;
}

std::vector<float> load_f32_vec(const checkpoint::Bundle& b, const checkpoint::TensorInfo& ti,
                                std::size_t expected) {
    SEPPIA_CHECK(tensor_numel(ti) == expected, "nemochonk::mtp: numel mismatch for " + ti.name);
    std::vector<std::byte> raw(ti.bytes);
    b.read_bytes(ti.name, raw.data(), raw.size());
    return seppia::decode_scalar_f32(ti.storage, raw.data(), raw.size(), expected, ti.name);
}

float* upload_f32(cuda::Heap& heap, const checkpoint::Bundle& b, const checkpoint::TensorInfo& ti,
                  std::size_t expected, Stream stream) {
    const auto vals = load_f32_vec(b, ti, expected);
    const std::size_t bytes = vals.size() * sizeof(float);
    auto* dst = static_cast<float*>(heap.alloc(bytes, k_align));
    CUDA_CHECK(cudaMemcpyAsync(dst, vals.data(), bytes, cudaMemcpyHostToDevice, stream));
    cuda::sync_setup(stream);
    return dst;
}

weights::Dense upload_dense_bf16_or_raw(cuda::Heap& heap, const checkpoint::Bundle& b,
                                        const checkpoint::TensorInfo& ti, int rows, int cols,
                                        Stream stream) {
    std::vector<std::byte> raw(ti.bytes);
    b.read_bytes(ti.name, raw.data(), raw.size());
    weights::Dense d{};
    d.rows = rows;
    d.cols = cols;
    d.layout = weights::DenseLayout::row_major;

    const auto fmt = model::storage_to_dense(ti.storage);
    if (fmt.has_value() && *fmt != weights::DenseFormat::bf16) {
        d.format = *fmt;
        void* dst = heap.alloc(raw.size(), k_align);
        CUDA_CHECK(cudaMemcpyAsync(dst, raw.data(), raw.size(), cudaMemcpyHostToDevice, stream));
        cuda::sync_setup(stream);
        d.data = dst;
        return d;
    }

    const std::size_t n =
        checked_mul_bytes(static_cast<std::size_t>(rows), static_cast<std::size_t>(cols), "mtp");
    std::vector<uint16_t> bf16(n);
    if (ti.storage == weights::Storage::bf16) {
        SEPPIA_CHECK(raw.size() == n * sizeof(uint16_t),
                     "nemochonk::mtp: bf16 byte size mismatch for " + ti.name);
        std::memcpy(bf16.data(), raw.data(), raw.size());
    } else {
        SEPPIA_CHECK(tensor_numel(ti) == n, "nemochonk::mtp: dense numel mismatch for " + ti.name);
        const std::vector<float> tmp =
            seppia::decode_scalar_f32(ti.storage, raw.data(), raw.size(), n, ti.name);
        for (std::size_t i = 0; i < n; ++i) bf16[i] = seppia::f32_to_bf16(tmp[i]);
    }
    d.format = weights::DenseFormat::bf16;
    void* dst = heap.alloc(n * sizeof(uint16_t), k_align);
    CUDA_CHECK(cudaMemcpyAsync(dst, bf16.data(), n * sizeof(uint16_t), cudaMemcpyHostToDevice,
                               stream));
    cuda::sync_setup(stream);
    d.data = dst;
    return d;
}

void parse_mtp_json_override(const std::filesystem::path& path, MtpConfig& cfg) {
    const std::filesystem::path dir =
        std::filesystem::is_directory(path) ? path : path.parent_path();
    for (const char* fname : {"params.json", "config.json"}) {
        const std::filesystem::path jp = dir / fname;
        if (!std::filesystem::exists(jp)) continue;
        const std::string text = read_small_file(jp);
        if (text.empty()) continue;
        try {
            const nlohmann::json root = nlohmann::json::parse(text);
            const nlohmann::json* m = nullptr;
            if (root.contains("mtp") && root["mtp"].is_object()) {
                m = &root["mtp"];
            } else if (root.contains("text_config") && root["text_config"].is_object() &&
                       root["text_config"].contains("mtp") &&
                       root["text_config"]["mtp"].is_object()) {
                m = &root["text_config"]["mtp"];
            }
            if (m == nullptr) continue;
            cfg.enabled = true;
            if (m->contains("n_layers") && (*m)["n_layers"].is_number_integer()) {
                cfg.n_layers = (*m)["n_layers"].get<int>();
            }
            if (m->contains("depth") && (*m)["depth"].is_number_integer()) {
                cfg.depth = (*m)["depth"].get<int>();
            }
            if (m->contains("is_moe") && (*m)["is_moe"].is_boolean()) {
                cfg.is_moe = (*m)["is_moe"].get<bool>();
            }
            if (m->contains("shortcut_moe") && (*m)["shortcut_moe"].is_boolean()) {
                cfg.shortcut_moe = (*m)["shortcut_moe"].get<bool>();
            }
            if (m->contains("index_share_for_mtp_iteration") &&
                (*m)["index_share_for_mtp_iteration"].is_boolean()) {
                cfg.index_share_for_mtp_iteration =
                    (*m)["index_share_for_mtp_iteration"].get<bool>();
            }
            if (m->contains("norm_strategy") && (*m)["norm_strategy"].is_string()) {
                cfg.norm_strategy = ((*m)["norm_strategy"].get<std::string>() == "eagle")
                                        ? MtpNormStrategy::eagle
                                        : MtpNormStrategy::megatron;
            }
            if (m->contains("dsa_heads") && (*m)["dsa_heads"].is_number_integer()) {
                cfg.dsa_heads = (*m)["dsa_heads"].get<int>();
            }
            return;
        } catch (...) {
        }
    }
}

}  // namespace

bool is_nemochonk_mtp_checkpoint(const std::filesystem::path& path) {
    if (path.empty() || !std::filesystem::exists(path)) return false;
    try {
        checkpoint::Bundle bundle(path);
        for (std::string_view nm : bundle.names()) {
            if (nm.starts_with("mtp.") || nm.starts_with("mtp_") ||
                nm.starts_with("language_model.mtp.") || nm.starts_with("model.mtp.") ||
                nm.find(".nextn.") != std::string_view::npos ||
                nm.find("eh_proj") != std::string_view::npos ||
                nm.find("enorm") != std::string_view::npos) {
                return true;
            }
        }
    } catch (...) {
        return false;
    }
    return false;
}

std::unique_ptr<MtpWeights> load_mtp_weights(const NemochonkRuntime& rt,
                                             const draft::Settings& settings, Stream stream) {
    const ArchConfig& arch = rt.arch();
    const ModelConfig& m = rt.config();
    auto w = std::make_unique<MtpWeights>();
    w->cfg = arch.mtp;
    w->cfg.enabled = true;

    std::unique_ptr<checkpoint::Bundle> bundle;
    if (settings.weights_path.has_value() && !settings.weights_path->empty()) {
        parse_mtp_json_override(*settings.weights_path, w->cfg);
        bundle = std::make_unique<checkpoint::Bundle>(*settings.weights_path);
    } else {
        bundle = std::make_unique<checkpoint::Bundle>(rt.runtime_cfg().model_path,
                                                      rt.runtime_cfg().extra_weights);
    }

    SEPPIA_CHECK(w->cfg.n_layers == 1, "nemochonk::mtp: n_layers must be 1");
    SEPPIA_CHECK(!w->cfg.index_share_for_mtp_iteration,
                 "nemochonk::mtp: index_share_for_mtp_iteration=true is unsupported");

    for (std::string_view nm : bundle->names()) {
        if (!w->cfg.shortcut_moe &&
            (nm.find("shortcut_moe") != std::string_view::npos ||
             nm.find("ffn_pre_exp_norm") != std::string_view::npos)) {
            if (nm.starts_with("mtp.") || nm.starts_with("language_model.mtp.") ||
                nm.starts_with("model.mtp.") ||
                (settings.weights_path.has_value() && !settings.weights_path->empty())) {
                throw std::invalid_argument(
                    "nemochonk::mtp: unexpected shortcut_moe tensor when shortcut_moe=false: " +
                    std::string(nm));
            }
        }
    }

    std::unordered_map<std::string, std::string> canon_to_raw;
    for (std::string_view raw : bundle->names()) {
        if (const auto mapped = map_safetensors_key(raw, arch.schedule);
            mapped.has_value() && !mapped->is_ignored && !mapped->canonical.empty()) {
            canon_to_raw.emplace(mapped->canonical, std::string(raw));
        }
    }
    auto find_canon_or = [&](std::string_view canon,
                             std::initializer_list<std::string> fallbacks) -> const checkpoint::TensorInfo* {
        if (const auto it = canon_to_raw.find(std::string(canon)); it != canon_to_raw.end()) {
            if (const auto* ti = bundle->find(it->second)) return ti;
        }
        return find_any(*bundle, fallbacks);
    };

    const int blk_idx = arch.schedule.num_blocks();
    const std::string bp = "blk." + std::to_string(blk_idx) + ".";
    const std::string mp = "mtp.";
    const std::string ml = "mtp.layers.0.";
    const std::string lml = "language_model.mtp.layers.0.";

    if (w->cfg.norm_strategy == MtpNormStrategy::megatron) {
        const auto* enorm_ti = find_canon_or(
            "mtp.enorm.weight",
            {bp + "nextn.enorm.weight", mp + "enorm.weight", "language_model.mtp.enorm.weight",
             ml + "enorm.weight", lml + "enorm.weight", bp + "enorm.weight"});
        SEPPIA_CHECK(enorm_ti != nullptr, "nemochonk::mtp: missing enorm.weight for megatron mode");
        w->enorm =
            upload_f32(w->heap, *bundle, *enorm_ti, static_cast<std::size_t>(m.hidden), stream);

        const auto* hnorm_ti = find_canon_or(
            "mtp.hnorm.weight",
            {bp + "nextn.hnorm.weight", mp + "hnorm.weight", "language_model.mtp.hnorm.weight",
             ml + "hnorm.weight", lml + "hnorm.weight", bp + "hnorm.weight"});
        SEPPIA_CHECK(hnorm_ti != nullptr, "nemochonk::mtp: missing hnorm.weight for megatron mode");
        w->hnorm =
            upload_f32(w->heap, *bundle, *hnorm_ti, static_cast<std::size_t>(m.hidden), stream);
    }

    const auto* eh_ti = find_canon_or(
        "mtp.eh_proj.weight",
        {bp + "nextn.eh_proj.weight", mp + "eh_proj.weight", "language_model.mtp.eh_proj.weight",
         ml + "eh_proj.weight", lml + "eh_proj.weight", bp + "eh_proj.weight"});
    SEPPIA_CHECK(eh_ti != nullptr, "nemochonk::mtp: missing eh_proj.weight");
    w->eh_proj =
        upload_dense_bf16_or_raw(w->heap, *bundle, *eh_ti, m.hidden, 2 * m.hidden, stream);

    const auto* anorm_ti = find_canon_or(
        "mtp.blk.0.attn_norm.weight",
        {bp + "attn_norm.weight", ml + "attention_norm.weight",
         lml + "attention_norm.weight", mp + "attn_norm.weight"});
    SEPPIA_CHECK(anorm_ti != nullptr, "nemochonk::mtp: missing attn_norm.weight");
    w->attn_norm =
        upload_f32(w->heap, *bundle, *anorm_ti, static_cast<std::size_t>(m.hidden), stream);

    const auto* wq_ti = find_canon_or(
        "mtp.blk.0.attn_q.weight",
        {bp + "attn_q.weight", ml + "attention.wq.weight", lml + "attention.wq.weight",
         mp + "attn_q.weight"});
    const auto* wk_ti = find_canon_or(
        "mtp.blk.0.attn_k.weight",
        {bp + "attn_k.weight", ml + "attention.wk.weight", lml + "attention.wk.weight",
         mp + "attn_k.weight"});
    const auto* wv_ti = find_canon_or(
        "mtp.blk.0.attn_v.weight",
        {bp + "attn_v.weight", ml + "attention.wv.weight", lml + "attention.wv.weight",
         mp + "attn_v.weight"});
    const auto* wo_ti = find_canon_or(
        "mtp.blk.0.attn_output.weight",
        {bp + "attn_output.weight", ml + "attention.wo.weight",
         lml + "attention.wo.weight", mp + "attn_output.weight"});
    SEPPIA_CHECK(wq_ti && wk_ti && wv_ti && wo_ti,
                 "nemochonk::mtp: missing attention Q/K/V/O projections");

    std::vector<std::pair<weights::Dense, bool>> dsa_projs;
    std::vector<std::vector<uint8_t>> dsa_scales;
    dsa_projs.emplace_back(
        upload_dense_bf16_or_raw(w->heap, *bundle, *wq_ti, m.q_heads * m.head_dim, m.hidden, stream),
        false);
    dsa_projs.emplace_back(
        upload_dense_bf16_or_raw(w->heap, *bundle, *wk_ti, m.kv_heads * m.head_dim, m.hidden, stream),
        false);
    dsa_projs.emplace_back(
        upload_dense_bf16_or_raw(w->heap, *bundle, *wv_ti, m.kv_heads * m.head_dim, m.hidden, stream),
        false);

    const auto* idx_k_ti = find_canon_or(
        "mtp.blk.0.indexer.attn_k.weight",
        {bp + "indexer.attn_k.weight", ml + "attention.indexer.wk.weight",
         lml + "attention.indexer.wk.weight"});
    const auto* idx_p_ti = find_canon_or(
        "mtp.blk.0.indexer.proj.weight",
        {bp + "indexer.proj.weight", ml + "attention.indexer.weights_proj.weight",
         lml + "attention.indexer.weights_proj.weight"});
    const auto* idx_qb_ti = find_canon_or(
        "mtp.blk.0.indexer.attn_q_b.weight",
        {bp + "indexer.attn_q_b.weight", ml + "attention.indexer.wq_b.weight",
         lml + "attention.indexer.wq_b.weight"});
    if (idx_k_ti != nullptr && idx_p_ti != nullptr && idx_qb_ti != nullptr) {
        w->has_indexer = true;
        const int idx_h = w->cfg.dsa_heads > 0 ? w->cfg.dsa_heads : m.indexer_q_heads;
        const int idx_d = w->cfg.dsa_head_dim > 0 ? w->cfg.dsa_head_dim : m.indexer_head_dim;
        dsa_projs.emplace_back(
            upload_dense_bf16_or_raw(w->heap, *bundle, *idx_k_ti, idx_d, m.hidden, stream), false);
        dsa_projs.emplace_back(
            upload_dense_bf16_or_raw(w->heap, *bundle, *idx_p_ti, idx_h, m.hidden, stream), false);
        w->dsa.idx_wq_b =
            upload_dense_bf16_or_raw(w->heap, *bundle, *idx_qb_ti, idx_h * idx_d, m.hidden, stream);

        const auto* iqn_w = find_canon_or(
            "mtp.blk.0.indexer.q_norm.weight",
            {bp + "indexer.q_norm.weight", ml + "attention.indexer.q_norm.weight",
             lml + "attention.indexer.q_norm.weight"});
        const auto* iqn_b = find_canon_or(
            "mtp.blk.0.indexer.q_norm.bias",
            {bp + "indexer.q_norm.bias", ml + "attention.indexer.q_norm.bias",
             lml + "attention.indexer.q_norm.bias"});
        const auto* ikn_w = find_canon_or(
            "mtp.blk.0.indexer.k_norm.weight",
            {bp + "indexer.k_norm.weight", ml + "attention.indexer.k_norm.weight",
             lml + "attention.indexer.k_norm.weight"});
        const auto* ikn_b = find_canon_or(
            "mtp.blk.0.indexer.k_norm.bias",
            {bp + "indexer.k_norm.bias", ml + "attention.indexer.k_norm.bias",
             lml + "attention.indexer.k_norm.bias"});
        SEPPIA_CHECK(iqn_w && iqn_b && ikn_w && ikn_b, "nemochonk::mtp: missing indexer norm weights");
        w->dsa.idx_q_norm_w =
            upload_f32(w->heap, *bundle, *iqn_w, static_cast<std::size_t>(m.hidden), stream);
        w->dsa.idx_q_norm_b =
            upload_f32(w->heap, *bundle, *iqn_b, static_cast<std::size_t>(m.hidden), stream);
        w->dsa.idx_k_norm_w =
            upload_f32(w->heap, *bundle, *ikn_w, static_cast<std::size_t>(idx_d), stream);
        w->dsa.idx_k_norm_b =
            upload_f32(w->heap, *bundle, *ikn_b, static_cast<std::size_t>(idx_d), stream);
    }

    dsa_scales.resize(dsa_projs.size());
    w->dsa.in_proj = build_stacked_proj_group(w->heap, dsa_projs, dsa_scales, stream);
    w->dsa.wo = upload_dense_bf16_or_raw(w->heap, *bundle, *wo_ti, m.hidden,
                                         m.q_heads * m.head_dim, stream);

    const auto* fnorm_ti = find_canon_or(
        "mtp.blk.0.ffn_norm.weight",
        {bp + "ffn_norm.weight", ml + "ffn_norm.weight", lml + "ffn_norm.weight",
         mp + "ffn_norm.weight"});
    SEPPIA_CHECK(fnorm_ti != nullptr, "nemochonk::mtp: missing ffn_norm.weight");
    w->ffn_norm =
        upload_f32(w->heap, *bundle, *fnorm_ti, static_cast<std::size_t>(m.hidden), stream);

    const auto* router_ti = find_canon_or(
        "mtp.blk.0.ffn_gate_inp.weight",
        {bp + "ffn_gate_inp.weight", ml + "feed_forward.gate.weight",
         lml + "feed_forward.gate.weight"});
    w->cfg.is_moe = (router_ti != nullptr);

    if (w->cfg.is_moe) {
        if (w->cfg.shortcut_moe) {
            const auto* pre_ti = find_canon_or(
                "mtp.blk.0.ffn_pre_exp_norm.weight",
                {bp + "ffn_pre_exp_norm.weight", ml + "shortcut_moe_pre_norm.weight",
                 lml + "shortcut_moe_pre_norm.weight"});
            if (pre_ti != nullptr) {
                w->ffn_pre_exp_norm = upload_f32(w->heap, *bundle, *pre_ti,
                                                 static_cast<std::size_t>(m.hidden), stream);
            }
        }
        const weights::Dense rw =
            upload_dense_bf16_or_raw(w->heap, *bundle, *router_ti, m.experts, m.hidden, stream);
        SEPPIA_CHECK(rw.format == weights::DenseFormat::bf16,
                     "nemochonk::mtp: router weight must be BF16");
        w->moe.router_w = static_cast<const __nv_bfloat16*>(rw.data);

        const auto* rbias_ti = find_canon_or(
            "mtp.blk.0.exp_probs_b.bias",
            {bp + "exp_probs_b.bias", ml + "feed_forward.e_score_correction_bias",
             lml + "feed_forward.e_score_correction_bias"});
        if (rbias_ti != nullptr) {
            w->moe.router_bias =
                upload_f32(w->heap, *bundle, *rbias_ti, static_cast<std::size_t>(m.experts), stream);
        }

        const auto* ldown_ti = find_canon_or(
            "mtp.blk.0.ffn_latent_down.weight",
            {bp + "ffn_latent_down.weight", ml + "feed_forward.fc1_latent_proj.weight",
             lml + "feed_forward.fc1_latent_proj.weight"});
        const auto* lup_ti = find_canon_or(
            "mtp.blk.0.ffn_latent_up.weight",
            {bp + "ffn_latent_up.weight", ml + "feed_forward.fc2_latent_proj.weight",
             lml + "feed_forward.fc2_latent_proj.weight"});
        const auto* rnorm_ti = find_canon_or(
            "mtp.blk.0.ffn_routed_norm.weight",
            {bp + "ffn_routed_norm.weight", ml + "feed_forward.routed_norm.weight",
             lml + "feed_forward.routed_norm.weight"});
        const auto* sw1_ti = find_canon_or(
            "mtp.blk.0.ffn_up_shexp.weight",
            {bp + "ffn_up_shexp.weight", ml + "feed_forward.shared_experts.w1.weight",
             lml + "feed_forward.shared_experts.w1.weight"});
        const auto* sw2_ti = find_canon_or(
            "mtp.blk.0.ffn_down_shexp.weight",
            {bp + "ffn_down_shexp.weight", ml + "feed_forward.shared_experts.w2.weight",
             lml + "feed_forward.shared_experts.w2.weight"});
        SEPPIA_CHECK(ldown_ti && lup_ti && rnorm_ti && sw1_ti && sw2_ti,
                     "nemochonk::mtp: missing MoE projection/shared tensors");
        w->moe.latent_down = upload_dense_bf16_or_raw(w->heap, *bundle, *ldown_ti,
                                                      arch.moe_latent_dim, m.hidden, stream);
        w->moe.latent_up = upload_dense_bf16_or_raw(w->heap, *bundle, *lup_ti, m.hidden,
                                                    arch.moe_latent_dim, stream);
        w->moe.routed_norm = upload_f32(w->heap, *bundle, *rnorm_ti,
                                        static_cast<std::size_t>(arch.moe_latent_dim), stream);
        w->moe.shared_w1 = upload_dense_bf16_or_raw(w->heap, *bundle, *sw1_ti, arch.moe_inter_size,
                                                    m.hidden, stream);
        w->moe.shared_w2 = upload_dense_bf16_or_raw(w->heap, *bundle, *sw2_ti, m.hidden,
                                                    arch.moe_inter_size, stream);

        const auto* eu_ti = find_any(
            *bundle, {bp + "ffn_up_exps.weight", ml + "feed_forward.experts.w1.weight",
                      lml + "feed_forward.experts.w1.weight"});
        const auto* ed_ti = find_any(
            *bundle, {bp + "ffn_down_exps.weight", ml + "feed_forward.experts.w2.weight",
                      lml + "feed_forward.experts.w2.weight"});
        if (eu_ti != nullptr && ed_ti != nullptr) {
            std::vector<std::byte> raw_u(eu_ti->bytes);
            bundle->read_bytes(eu_ti->name, raw_u.data(), raw_u.size());
            void* dev_u = w->heap.alloc(raw_u.size(), k_align);
            CUDA_CHECK(cudaMemcpyAsync(dev_u, raw_u.data(), raw_u.size(), cudaMemcpyHostToDevice,
                                       stream));

            std::vector<std::byte> raw_d(ed_ti->bytes);
            bundle->read_bytes(ed_ti->name, raw_d.data(), raw_d.size());
            void* dev_d = w->heap.alloc(raw_d.size(), k_align);
            CUDA_CHECK(cudaMemcpyAsync(dev_d, raw_d.data(), raw_d.size(), cudaMemcpyHostToDevice,
                                       stream));
            cuda::sync_setup(stream);

            const auto fmt_u = model::storage_to_expert(eu_ti->storage);
            const auto fmt_d = model::storage_to_expert(ed_ti->storage);
            SEPPIA_CHECK(fmt_u.has_value() && fmt_d.has_value(),
                         "nemochonk::mtp: unsupported MoE expert storage format");
            w->moe.experts.w13 = dev_u;
            w->moe.experts.w2 = dev_d;
            w->moe.experts.w13_format = *fmt_u;
            w->moe.experts.w2_format = *fmt_d;
            w->moe.experts.gate_up = weights::GateUpLayout::nongated;
        } else {
            const std::size_t w1_exp_b = static_cast<std::size_t>(arch.moe_inter_size) *
                                         static_cast<std::size_t>(arch.moe_latent_dim) / 32u * 17u;
            const std::size_t w2_exp_b = static_cast<std::size_t>(arch.moe_latent_dim) *
                                         static_cast<std::size_t>(arch.moe_inter_size) / 32u * 17u;
            auto* dst_w1 = static_cast<std::byte*>(
                w->heap.alloc(w1_exp_b * static_cast<std::size_t>(m.experts), k_align));
            auto* dst_w2 = static_cast<std::byte*>(
                w->heap.alloc(w2_exp_b * static_cast<std::size_t>(m.experts), k_align));
            std::vector<uint8_t> bw1(w1_exp_b), bw2(w2_exp_b), raw_u8, raw_sc;
            for (int e = 0; e < m.experts; ++e) {
                const std::string ep = "mtp.blk.0.experts." + std::to_string(e) + ".";
                const auto* w1_ti = find_canon_or(ep + "w1.weight", {});
                const auto* s1_ti = find_canon_or(ep + "w1.weight_scale", {});
                const auto* w2_ti = find_canon_or(ep + "w2.weight", {});
                const auto* s2_ti = find_canon_or(ep + "w2.weight_scale", {});
                SEPPIA_CHECK(w1_ti && s1_ti && w2_ti && s2_ti,
                             "nemochonk::mtp: missing per-expert MXFP4 tensor");
                raw_u8.resize(w1_ti->bytes);
                raw_sc.resize(s1_ti->bytes);
                bundle->read_bytes(w1_ti->name, raw_u8.data(), raw_u8.size());
                bundle->read_bytes(s1_ti->name, raw_sc.data(), raw_sc.size());
                repack_mxfp4_even_odd_to_split_half(raw_u8.data(), raw_sc.data(), bw1.data(),
                                                    arch.moe_inter_size, arch.moe_latent_dim);
                CUDA_CHECK(cudaMemcpyAsync(dst_w1 + static_cast<std::size_t>(e) * w1_exp_b,
                                           bw1.data(), w1_exp_b, cudaMemcpyHostToDevice, stream));
                raw_u8.resize(w2_ti->bytes);
                raw_sc.resize(s2_ti->bytes);
                bundle->read_bytes(w2_ti->name, raw_u8.data(), raw_u8.size());
                bundle->read_bytes(s2_ti->name, raw_sc.data(), raw_sc.size());
                repack_mxfp4_even_odd_to_split_half(raw_u8.data(), raw_sc.data(), bw2.data(),
                                                    arch.moe_latent_dim, arch.moe_inter_size);
                CUDA_CHECK(cudaMemcpyAsync(dst_w2 + static_cast<std::size_t>(e) * w2_exp_b,
                                           bw2.data(), w2_exp_b, cudaMemcpyHostToDevice, stream));
                if ((e & 15) == 15) cuda::sync_setup(stream);
            }
            cuda::sync_setup(stream);
            w->moe.experts.w13 = dst_w1;
            w->moe.experts.w2 = dst_w2;
            w->moe.experts.w13_format = weights::ExpertFormat::mxfp4;
            w->moe.experts.w2_format = weights::ExpertFormat::mxfp4;
            w->moe.experts.gate_up = weights::GateUpLayout::nongated;
        }
    } else {
        const auto* w1_ti = find_canon_or(
            "mtp.blk.0.ffn_up.weight",
            {bp + "ffn_up.weight", ml + "feed_forward.w1.weight",
             lml + "feed_forward.w1.weight", mp + "ffn_up.weight"});
        const auto* w2_ti = find_canon_or(
            "mtp.blk.0.ffn_down.weight",
            {bp + "ffn_down.weight", ml + "feed_forward.w2.weight",
             lml + "feed_forward.w2.weight", mp + "ffn_down.weight"});
        SEPPIA_CHECK(w1_ti && w2_ti, "nemochonk::mtp: missing dense FFN weights");
        const int inter = static_cast<int>(w1_ti->shape.size() >= 2 ? w1_ti->shape[1] : arch.dense_inter_size);
        w->dense_ffn.w1 = upload_dense_bf16_or_raw(w->heap, *bundle, *w1_ti, inter, m.hidden, stream);
        w->dense_ffn.w2 = upload_dense_bf16_or_raw(w->heap, *bundle, *w2_ti, m.hidden, inter, stream);
    }

    const auto* onorm_ti = find_canon_or(
        "mtp.shared_head_norm.weight",
        {bp + "nextn.shared_head_norm.weight", mp + "norm.weight", "language_model.mtp.norm.weight",
         ml + "norm.weight", lml + "norm.weight", bp + "output_norm.weight"});
    if (onorm_ti != nullptr) {
        w->out_norm =
            upload_f32(w->heap, *bundle, *onorm_ti, static_cast<std::size_t>(m.hidden), stream);
    } else {
        w->out_norm = rt.weights().output_norm;
    }

    w->hash = math::hash_combine(rt.model_hash(), static_cast<uint64_t>(w->cfg.depth));
    return w;
}

MtpDrafter::MtpDrafter(NemochonkRuntime& rt, const draft::Settings& settings, int max_ctx_tokens)
    : rt_(rt),
      weights_(load_mtp_weights(rt, settings, rt.stream())),
      kv_fmt_(rt.kv_format()) {
    const int req_depth =
        settings.max_tokens_explicit && settings.max_tokens > 0
            ? settings.max_tokens
            : (weights_->cfg.depth > 0 ? weights_->cfg.depth : k_mtp_default_depth);
    max_steps_ = std::clamp(req_depth, 1, k_max_decode_m - 1);
    active_steps_ = max_steps_;
    max_tokens_explicit_ = settings.max_tokens_explicit;
    fingerprint_hash_ = math::hash_combine(weights_->hash, static_cast<uint64_t>(max_steps_));
    alloc_kv_and_buffers(std::max(max_ctx_tokens, 64), rt.stream());
}

MtpDrafter::~MtpDrafter() noexcept = default;

void MtpDrafter::set_active_steps(int steps) noexcept {
    active_steps_ = std::clamp(steps, 0, max_steps_);
}

void MtpDrafter::alloc_kv_and_buffers(int max_ctx_tokens, Stream stream) {
    max_ctx_ = max_ctx_tokens;
    const ModelConfig& m = rt_.config();
    const KvLayerBytes kb = single_layer_kv_bytes(kv_fmt_, max_ctx_, m);

    Bump b;
    const std::size_t k_off = model::bump_offset(b, kb.k);
    const std::size_t v_off = model::bump_offset(b, kb.v);
    const std::size_t aux_off = kb.aux > 0 ? model::bump_offset(b, kb.aux) : 0;
    const std::size_t pool_off = weights_->has_indexer ? model::bump_offset(b, kb.pool) : 0;

    std::size_t ks_off = 0;
    std::size_t vs_off = 0;
    std::size_t kw_off = 0;
    std::size_t vw_off = 0;
    if (kv::is_sealed(kv_fmt_)) {
        const std::size_t sink_b = kernels::attn::gqa_seal_sink_bytes(m.kv_heads, m.head_dim);
        const std::size_t win_b = kernels::attn::gqa_seal_win_bytes(m.kv_heads, m.head_dim);
        ks_off = model::bump_offset(b, sink_b);
        vs_off = model::bump_offset(b, sink_b);
        kw_off = model::bump_offset(b, win_b);
        vw_off = model::bump_offset(b, win_b);
    }

    kv_total_bytes_ = b.offset;
    kv_arena_ = cuda::Arena(kv_total_bytes_);
    CUDA_CHECK(cudaMemsetAsync(kv_arena_.data(), 0, kv_total_bytes_, stream));
    auto* base = static_cast<std::byte*>(kv_arena_.data());
    kv_k_ = base + k_off;
    kv_v_ = base + v_off;
    kv_aux_ = kb.aux > 0 ? (base + aux_off) : nullptr;
    idx_k_pool_ = weights_->has_indexer ? reinterpret_cast<uint8_t*>(base + pool_off) : nullptr;
    if (kv::is_sealed(kv_fmt_)) {
        kv_k_sink_ = base + ks_off;
        kv_v_sink_ = base + vs_off;
        kv_k_win_ = base + kw_off;
        kv_v_win_ = base + vw_off;
    }

    Bump ib;
    const std::size_t ptok_off = model::bump_offset(ib, k_max_decode_m * sizeof(int32_t));
    const std::size_t pcnt_off = model::bump_offset(ib, sizeof(int32_t));
    const std::size_t lh_off =
        model::bump_offset(ib, static_cast<std::size_t>(m.hidden) * sizeof(uint16_t));
    const std::size_t clh_off =
        model::bump_offset(ib, static_cast<std::size_t>(m.hidden) * sizeof(uint16_t));
    const std::size_t sh0_off =
        model::bump_offset(ib, static_cast<std::size_t>(m.hidden) * sizeof(uint16_t));
    const std::size_t sh1_off =
        model::bump_offset(ib, static_cast<std::size_t>(m.hidden) * sizeof(uint16_t));
    const std::size_t stok_off = model::bump_offset(ib, k_max_decode_m * sizeof(int32_t));
    const std::size_t spos_off = model::bump_offset(ib, k_max_decode_m * 2u * sizeof(int64_t));
    const std::size_t slog_off =
        model::bump_offset(ib, static_cast<std::size_t>(m.vocab_size) * sizeof(float));
    io_arena_ = cuda::Arena(ib.offset);
    CUDA_CHECK(cudaMemsetAsync(io_arena_.data(), 0, ib.offset, stream));
    auto* ibase = static_cast<std::byte*>(io_arena_.data());
    dev_prop_tokens_ = reinterpret_cast<int32_t*>(ibase + ptok_off);
    dev_prop_count_ = reinterpret_cast<int32_t*>(ibase + pcnt_off);
    dev_last_h_ = reinterpret_cast<__nv_bfloat16*>(ibase + lh_off);
    dev_ckpt_last_h_ = reinterpret_cast<__nv_bfloat16*>(ibase + clh_off);
    dev_step_h_[0] = reinterpret_cast<__nv_bfloat16*>(ibase + sh0_off);
    dev_step_h_[1] = reinterpret_cast<__nv_bfloat16*>(ibase + sh1_off);
    dev_step_tok_ = reinterpret_cast<int32_t*>(ibase + stok_off);
    dev_step_pos_ = reinterpret_cast<int64_t*>(ibase + spos_off);
    dev_logits_ = reinterpret_cast<float*>(ibase + slog_off);

    const std::size_t h_tok_b = math::align_up(sizeof(int32_t) * k_max_decode_m, k_align);
    const std::size_t h_cnt_b = math::align_up(sizeof(int32_t), k_align);
    const std::size_t h_pos_b = math::align_up(sizeof(int64_t) * k_max_decode_m * 2u, k_align);
    auto hpin = cuda::try_pin(h_tok_b + h_cnt_b + h_pos_b);
    SEPPIA_CHECK(hpin.has_value(), "nemochonk::mtp: failed to pin host IO buffer");
    host_io_pinned_ = std::move(*hpin);
    auto* hp = static_cast<std::byte*>(host_io_pinned_.data());
    host_step_tok_ = reinterpret_cast<int32_t*>(hp);
    hp += h_tok_b;
    host_prop_count_ = reinterpret_cast<int32_t*>(hp);
    hp += h_cnt_b;
    host_step_pos_ = reinterpret_cast<int64_t*>(hp);
    cuda::sync_setup(stream);
}

void MtpDrafter::ensure_prompt_tok_cap(int tokens) {
    if (tokens <= prompt_tok_cap_ && dev_prompt_toks_ != nullptr) return;
    const int cap = std::max(tokens, 64);
    prompt_tok_arena_ = cuda::Arena(static_cast<std::size_t>(cap) * sizeof(int32_t));
    dev_prompt_toks_ = static_cast<int32_t*>(prompt_tok_arena_.data());
    prompt_tok_cap_ = cap;
}

draft::Proposal MtpDrafter::proposal_buffers() const noexcept {
    draft::Proposal p{};
    p.tokens_dev = dev_prop_tokens_;
    p.count_dev = dev_prop_count_;
    p.max_tokens = active_steps_;
    p.host_count = active_steps_;
    return p;
}

void MtpDrafter::reset(Stream stream) {
    kv_pos_ = 0;
    ctx_tokens_.clear();
    has_last_h_ = false;
    if (kv_arena_.data() != nullptr && kv_total_bytes_ > 0) {
        CUDA_CHECK(cudaMemsetAsync(kv_arena_.data(), 0, kv_total_bytes_, stream));
    }
}

void MtpDrafter::emit_single_step(nn::Ctx& c, const int32_t* tok_dev,
                                  const __nv_bfloat16* h_in_dev, int rows, int pos0,
                                  const int64_t* pos_dev, bool is_prefill, bool sparse_dsa,
                                  __nv_bfloat16* h_out_dev, float* logits_out,
                                  int32_t* argmax_out, bool use_pruned_argmax) {
    auto sc = c.scope();
    const ModelConfig& m = rt_.config();
    const ArchConfig& arch = rt_.arch();
    const int dim = m.hidden;

    auto emb = c.alloc<__nv_bfloat16>(rows, dim);
    if (rt_.weights().embed_on_host) {
        if (!c.is_measuring()) {
            const std::size_t bytes =
                static_cast<std::size_t>(rows) * static_cast<std::size_t>(dim) * sizeof(uint16_t);
            CUDA_CHECK(cudaMemcpyAsync(emb.data, rt_.state().dev_embed_stage, bytes,
                                       cudaMemcpyDeviceToDevice, c.stream));
        }
    } else {
        nn::Embedding{rt_.weights().embed, nullptr, &rt_.paths(), m.rms_norm_eps}.forward(
            c, tok_dev, rows, emb);
    }

    const __nv_bfloat16* e_cat = emb.data;
    nn::Tensor<__nv_bfloat16> e_norm{};
    if (weights_->cfg.norm_strategy == MtpNormStrategy::megatron && weights_->enorm != nullptr) {
        e_norm = c.alloc<__nv_bfloat16>(rows, dim);
        nn::RmsNorm<__nv_bfloat16, float>{weights_->enorm, m.rms_norm_eps}.forward(c, emb, e_norm);
        e_cat = e_norm.data;
    }

    const __nv_bfloat16* h_cat = h_in_dev;
    nn::Tensor<__nv_bfloat16> h_norm{};
    if (weights_->cfg.norm_strategy == MtpNormStrategy::megatron && weights_->hnorm != nullptr) {
        h_norm = c.alloc<__nv_bfloat16>(rows, dim);
        nn::RmsNorm<__nv_bfloat16, float>{weights_->hnorm, m.rms_norm_eps}.forward(
            c, nn::Tensor<const __nv_bfloat16>{h_in_dev, rows, dim}, h_norm);
        h_cat = h_norm.data;
    }

    auto eh_cat = c.alloc<__nv_bfloat16>(rows, 2 * dim);
    if (!c.is_measuring()) {
        kernels_nc::concat_bf16_rows(e_cat, h_cat, eh_cat.data, rows, dim, c.stream);
    }

    auto x = c.alloc<__nv_bfloat16>(rows, dim);
    nn::Linear{weights_->eh_proj, nullptr, &rt_.facts(), &rt_.paths()}.forward(c, eh_cat, x);

    nn::Tensor<__nv_bfloat16> x_moe_pre{};
    const bool pre_moe_shortcut =
        weights_->cfg.is_moe && weights_->cfg.shortcut_moe && weights_->ffn_pre_exp_norm != nullptr;
    if (pre_moe_shortcut) {
        x_moe_pre = c.alloc<__nv_bfloat16>(rows, dim);
        nn::RmsNorm<__nv_bfloat16, float>{weights_->ffn_pre_exp_norm, m.rms_norm_eps}.forward(
            c, x, x_moe_pre);
    }

    auto x_attn = c.alloc<__nv_bfloat16>(rows, dim);
    nn::RmsNorm<__nv_bfloat16, float>{weights_->attn_norm, m.rms_norm_eps}.forward(c, x, x_attn);

    const std::size_t n_slices = weights_->dsa.in_proj.slices.size();
    std::vector<__nv_bfloat16*> sl(n_slices, nullptr);
    weights_->dsa.in_proj.forward(c, x_attn, rt_.facts(), rt_.paths(), sl, 0);
    const __nv_bfloat16* const q = sl[0];
    const __nv_bfloat16* const k = sl[1];
    const __nv_bfloat16* const v = sl[2];

    const kernels::attn::GqaShape gshape{m.q_heads, m.kv_heads, m.head_dim};
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(m.head_dim));
    const int idx_h = weights_->cfg.dsa_heads > 0 ? weights_->cfg.dsa_heads : m.indexer_q_heads;
    const int idx_d = weights_->cfg.dsa_head_dim > 0 ? weights_->cfg.dsa_head_dim : m.indexer_head_dim;
    const int idx_budget = weights_->cfg.dsa_topk > 0 ? weights_->cfg.dsa_topk : m.indexer_budget;

    if (!c.is_measuring()) {
        kernels::attn::GqaPackKv pk{
            .format = kv_fmt_,
            .k = k,
            .v = v,
            .tokens = rows,
            .pos0 = pos0,
            .pos_dev = pos_dev,
            .k_cache = kv_k_,
            .v_cache = kv_v_,
            .aux_cache = kv_aux_,
            .k_sink = kv_k_sink_,
            .v_sink = kv_v_sink_,
            .k_win = kv_k_win_,
            .v_win = kv_v_win_,
            .shape = gshape,
        };
        if (weights_->has_indexer && n_slices >= 5) {
            kernels::attn::QsaIndexAppend ap{
                .k_raw = sl[3],
                .k_norm_weight = weights_->dsa.idx_k_norm_w,
                .norm_eps = weights_->cfg.dsa_norm_eps,
                .rotary_dim = 0,
                .rope_theta = m.rope_theta,
                .head_dim = idx_d,
                .compress_ratio = 1,
                .tokens = rows,
                .pos0 = pos0,
                .pos_dev = pos_dev,
                .k_raw_tail = nullptr,
                .k_pool_fp8 = idx_k_pool_,
                .save_tail = false,
                .k_norm_bias = weights_->dsa.idx_k_norm_b,
            };
            kernels::attn::gqa_pack_and_index_append(pk, ap, c.stream);
        } else {
            kernels::attn::gqa_pack_kv(pk, c.stream);
        }
    }

    int32_t* selected_blocks_ptr = nullptr;
    int top_blocks = 0;
    if (weights_->has_indexer && sparse_dsa && n_slices >= 5) {
        top_blocks = idx_budget;
        const float idx_score_scale =
            1.0f / std::sqrt(static_cast<float>(idx_d) * static_cast<float>(idx_h));
        auto q_norm = c.alloc<__nv_bfloat16>(rows, dim);
        nn::LayerNorm<__nv_bfloat16, float>{weights_->dsa.idx_q_norm_w, weights_->dsa.idx_q_norm_b,
                                            weights_->cfg.dsa_norm_eps}
            .forward(c, x_attn, q_norm);
        auto q_idx = c.alloc<__nv_bfloat16>(rows, idx_h * idx_d);
        nn::Linear{weights_->dsa.idx_wq_b, nullptr, &rt_.facts(), &rt_.paths()}.forward(
            c, q_norm, q_idx);
        auto sel_blocks = c.alloc<int32_t>(rows, top_blocks);
        auto sel_counts = c.alloc<int32_t>(rows, 1);
        selected_blocks_ptr = sel_blocks.data;

        const std::size_t sbytes = kernels::attn::qsa_index_select_scratch_bytes(rows, max_ctx_);
        auto sel_ws = c.alloc_ws(sbytes);
        if (!c.is_measuring()) {
            kernels::attn::QsaIndexSelect sa{
                .q_idx = q_idx.data,
                .k_pool_fp8 = idx_k_pool_,
                .m = rows,
                .q_heads = idx_h,
                .head_dim = idx_d,
                .compress_ratio = 1,
                .budget_tokens = idx_budget,
                .pos0 = pos0,
                .pos_dev = pos_dev,
                .max_blocks = max_ctx_,
                .scratch = sel_ws.data,
                .scratch_bytes = sel_ws.bytes,
                .selected_blocks = sel_blocks.data,
                .selected_counts = sel_counts.data,
                .tree_mode = false,
                .sort_output = false,
                .q_weights_bf16 = reinterpret_cast<const uint16_t*>(sl[4]),
                .score_scale = idx_score_scale,
            };
            kernels::attn::qsa_index_select(sa, c.stream);
        }
    }

    auto attn_out = c.alloc<__nv_bfloat16>(rows, m.q_heads * m.head_dim);
    if (is_prefill) {
        const int kv_len = pos0 + rows;
        const std::size_t ws_b = kernels::attn::gqa_prefill_scratch_bytes(kv_fmt_, kv_len, gshape);
        auto pf_ws = c.alloc_ws(ws_b);
        if (!c.is_measuring()) {
            kernels::attn::GqaPrefill pf{
                .q = q,
                .format = kv_fmt_,
                .k_cache = kv_k_,
                .v_cache = kv_v_,
                .aux_cache = kv_aux_,
                .k_sink = kv_k_sink_,
                .v_sink = kv_v_sink_,
                .k_win = kv_k_win_,
                .v_win = kv_v_win_,
                .tokens = rows,
                .pos0 = pos0,
                .kv_len = kv_len,
                .selected_blocks = selected_blocks_ptr,
                .top_blocks = top_blocks,
                .compress_ratio = 1,
                .budget_tokens = idx_budget,
                .scale = attn_scale,
                .out = attn_out.data,
                .shape = gshape,
                .scratch = pf_ws.data,
                .scratch_bytes = pf_ws.bytes,
            };
            kernels::attn::gqa_prefill(pf, c.stream);
        }
    } else {
        const std::size_t ws_b = kernels::attn::gqa_decode_scratch_bytes(rows, gshape);
        auto dec_ws = c.alloc_ws(ws_b);
        if (!c.is_measuring()) {
            kernels::attn::GqaDecode dec{
                .q = q,
                .m = rows,
                .format = kv_fmt_,
                .k_cache = kv_k_,
                .v_cache = kv_v_,
                .aux_cache = kv_aux_,
                .k_sink = kv_k_sink_,
                .v_sink = kv_v_sink_,
                .k_win = kv_k_win_,
                .v_win = kv_v_win_,
                .pos0 = pos0,
                .pos_dev = pos_dev,
                .max_ctx_tokens = max_ctx_,
                .selected_blocks = selected_blocks_ptr,
                .top_blocks = top_blocks,
                .compress_ratio = 1,
                .budget_tokens = idx_budget,
                .scale = attn_scale,
                .scratch = dec_ws.data,
                .scratch_bytes = dec_ws.bytes,
                .out = attn_out.data,
                .shape = gshape,
                .sms = rt_.facts().sms,
            };
            (void)kernels::attn::gqa_decode(dec, c.stream);
        }
    }

    auto o_proj = c.alloc<__nv_bfloat16>(rows, dim);
    nn::Linear{weights_->dsa.wo, nullptr, &rt_.facts(), &rt_.paths()}.forward(c, attn_out, o_proj);
    nn::add_inplace(c, x, o_proj);

    auto x_ffn = c.alloc<__nv_bfloat16>(rows, dim);
    nn::RmsNorm<__nv_bfloat16, float>{weights_->ffn_norm, m.rms_norm_eps}.forward(c, x, x_ffn);

    if (weights_->cfg.is_moe) {
        auto shared_out = c.alloc<__nv_bfloat16>(rows, dim);
        auto routed_out = c.alloc<__nv_bfloat16>(rows, dim);
        nn::Mlp shared_mlp{
            .fc1 = nn::Linear{weights_->moe.shared_w1, nullptr, &rt_.facts(), &rt_.paths()},
            .up = {},
            .fc2 = nn::Linear{weights_->moe.shared_w2, nullptr, &rt_.facts(), &rt_.paths()},
            .act = nn::Activation::squared_relu_tanh,
            .chunk_rows = 4096,
            .act_clamp = arch.act_clamp,
        };
        shared_mlp.forward(c, x_ffn, shared_out);

        nn::Tensor<const __nv_bfloat16> x_routed = pre_moe_shortcut ? x_moe_pre : x_ffn;
        auto x_lat = c.alloc<__nv_bfloat16>(rows, arch.moe_latent_dim);
        nn::Linear{weights_->moe.latent_down, nullptr, &rt_.facts(), &rt_.paths()}.forward(
            c, x_routed, x_lat);

        kernels::moe::Shape mshape{
            .hidden = arch.moe_latent_dim,
            .inter = arch.moe_inter_size,
            .experts = m.experts,
            .top_k = m.top_k,
            .softcap_act = false,
            .swiglu_limit = 0.0f,
            .act = kernels::moe::MoeAct::squared_relu_tanh,
            .act_clamp = arch.act_clamp,
        };
        const State& st = rt_.state();
        const kernels::moe::Workspace mws{st.moe_scratch, st.moe_scratch_bytes, st.moe_counters,
                                          st.moe_counter_bytes};
        nn::MoE moe{
            .experts = weights_->moe.experts,
            .router_w = nullptr,
            .router_bias = weights_->moe.router_bias,
            .facts = &rt_.facts(),
            .paths = &rt_.paths(),
            .shape = mshape,
            .blas_workspace_bytes = kernels::blas::k_default_workspace_bytes,
            .lora = nullptr,
            .router_score = m.router_score,
            .routed_scaling_factor = m.routed_scaling_factor,
        };

        auto lat_out = c.alloc<__nv_bfloat16>(rows, arch.moe_latent_dim);
        if (!is_prefill && rows <= k_max_decode_m) {
            auto idx = c.alloc<int32_t>(rows, m.top_k);
            auto wts = c.alloc<float>(rows, m.top_k);
            auto lat_f32 = c.alloc<float>(rows, arch.moe_latent_dim);
            if (!c.is_measuring()) {
                const kernels::dense::Workspace rws{st.router_scratch, st.router_scratch_bytes,
                                                    st.router_counters, st.router_counter_bytes};
                kernels::dense::Router rargs{
                    .x_bf16 = x_routed.data,
                    .m = rows,
                    .w_bf16 = weights_->moe.router_w,
                    .bias = weights_->moe.router_bias,
                    .idx = idx.data,
                    .wts = wts.data,
                    .hidden = dim,
                    .experts = m.experts,
                    .top_k = m.top_k,
                    .workspace = rws,
                    .score = m.router_score,
                    .routed_scaling_factor = m.routed_scaling_factor,
                };
                kernels::dense::router(rargs, rt_.facts(), rt_.paths(), c.stream);
            }
            moe.decode(c, x_lat, idx.data, wts.data, nullptr, nullptr, lat_f32.data, nullptr,
                       nullptr, mws);
            if (!c.is_measuring()) {
                kernels::norm::f32_to_bf16(lat_f32.data, lat_out.data, lat_out.numel(), c.stream);
            }
        } else {
            auto rlog = c.alloc<float>(rows, m.experts);
            {
                auto bsc = c.scope();
                auto bws = c.alloc_ws(kernels::blas::k_default_workspace_bytes);
                if (!c.is_measuring()) {
                    kernels::blas::bf16_gemm(x_routed.data, dim, weights_->moe.router_w, dim,
                                             rlog.data, m.experts, true, rows, m.experts, dim,
                                             bws.data, bws.bytes, c.stream,
                                             rt_.paths().prefill_gemm, rt_.facts().sms);
                }
            }
            moe.prefill(c, x_lat, rlog.data, lat_out, mws, nullptr, m.router_score);
        }

        auto lat_norm = c.alloc<__nv_bfloat16>(rows, arch.moe_latent_dim);
        nn::RmsNorm<__nv_bfloat16, float>{weights_->moe.routed_norm, m.rms_norm_eps}.forward(
            c, lat_out, lat_norm);
        nn::Linear{weights_->moe.latent_up, nullptr, &rt_.facts(), &rt_.paths()}.forward(
            c, lat_norm, routed_out);
        nn::add_inplace(c, x, shared_out);
        nn::add_inplace(c, x, routed_out);
    } else {
        auto ffn_out = c.alloc<__nv_bfloat16>(rows, dim);
        nn::Mlp dense_mlp{
            .fc1 = nn::Linear{weights_->dense_ffn.w1, nullptr, &rt_.facts(), &rt_.paths()},
            .up = {},
            .fc2 = nn::Linear{weights_->dense_ffn.w2, nullptr, &rt_.facts(), &rt_.paths()},
            .act = nn::Activation::squared_relu_tanh,
            .chunk_rows = 4096,
            .act_clamp = arch.act_clamp,
        };
        dense_mlp.forward(c, x_ffn, ffn_out);
        nn::add_inplace(c, x, ffn_out);
    }

    nn::Tensor<__nv_bfloat16> h_final =
        h_out_dev != nullptr ? nn::Tensor<__nv_bfloat16>{h_out_dev, rows, dim}
                             : c.alloc<__nv_bfloat16>(rows, dim);
    nn::RmsNorm<__nv_bfloat16, float>{weights_->out_norm, m.rms_norm_eps}.forward(c, x, h_final);

    if (use_pruned_argmax && argmax_out != nullptr && rt_.state().pruned_unembed.ready) {
        if (!c.is_measuring()) {
            const auto h = rt_.state().pruned_unembed.handle();
            kernels::head::pruned::argmax(h_final.data, rows, h.weights, h.index, argmax_out, h.ws,
                                          c.stream, nullptr, arch.softmax_tanh_gating);
        }
        return;
    }

    if (logits_out != nullptr) {
        nn::Tensor<float> lout{logits_out, rows, m.vocab_size};
        nn::LmHead{rt_.weights().lm_head, &rt_.facts(), &rt_.paths()}.forward(c, h_final, lout);
        if (!c.is_measuring() && arch.softmax_tanh_gating > 0.0f) {
            kernels_nc::apply_logit_softcap_f32(lout.data, lout.numel(), arch.softmax_tanh_gating,
                                                c.stream);
        }
        if (argmax_out != nullptr && !c.is_measuring()) {
            const State& st = rt_.state();
            const kernels::head::Workspace hws{st.head_scratch, st.head_scratch_bytes,
                                               st.head_counters, st.head_counter_bytes};
            nn::Sampler{}.argmax(c, lout, argmax_out, m.vocab_size, hws);
        }
    }
}

void MtpDrafter::feed_pairs(const int32_t* tok_dev, const __nv_bfloat16* h_dev, int count,
                            int start_kv_pos, bool is_prefill, Stream stream) {
    if (count <= 0 || start_kv_pos + count > max_ctx_) return;
    State& st = rt_.state_mut();
    void* scratch = is_prefill && st.prefill_scratch.data() != nullptr ? st.prefill_scratch.data()
                                                                       : st.decode_scratch.data();
    const std::size_t cap = is_prefill && st.prefill_scratch.data() != nullptr
                                ? st.prefill_scratch.capacity_bytes()
                                : st.decode_scratch.capacity_bytes();
    nn::Ctx c = nn::Ctx::over(scratch, cap, stream);
    const bool sparse = weights_->has_indexer && (start_kv_pos + count > rt_.config().indexer_budget);
    emit_single_step(c, tok_dev, h_dev, count, start_kv_pos, nullptr, is_prefill, sparse, nullptr,
                     nullptr, nullptr, false);
    kv_pos_ = start_kv_pos + count;
}

void MtpDrafter::note_prompt(std::span<const int32_t> tokens, const uint16_t* taps_bf16_dev,
                             int start_token_pos, Stream stream) {
    const int n = static_cast<int>(tokens.size());
    if (n <= 0) return;

    if (static_cast<int>(ctx_tokens_.size()) < start_token_pos + n) {
        ctx_tokens_.resize(static_cast<std::size_t>(start_token_pos + n), 0);
    }
    std::copy(tokens.begin(), tokens.end(),
              ctx_tokens_.begin() + static_cast<std::ptrdiff_t>(start_token_pos));

    if (taps_bf16_dev == nullptr) return;

    const ModelConfig& m = rt_.config();
    const auto* h_ptr = reinterpret_cast<const __nv_bfloat16*>(taps_bf16_dev);
    const std::size_t row_bytes = static_cast<std::size_t>(m.hidden) * sizeof(uint16_t);

    if (start_token_pos > 0 && has_last_h_) {
        const int32_t t0 = tokens[0];
        *host_step_tok_ = t0;
        CUDA_CHECK(cudaMemcpyAsync(dev_step_tok_, host_step_tok_, sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream));
        if (rt_.weights().embed_on_host) {
            nn::Ctx ec = nn::Ctx::over(rt_.state().decode_scratch.data(),
                                       rt_.state().decode_scratch.capacity_bytes(), stream);
            nn::Embedding{rt_.weights().embed, nullptr, &rt_.paths(), m.rms_norm_eps}.forward_host(
                ec, std::span<const int32_t>(host_step_tok_, 1),
                nn::Tensor<__nv_bfloat16>{rt_.state().dev_embed_stage, 1, m.hidden});
        }
        feed_pairs(dev_step_tok_, dev_last_h_, 1, start_token_pos - 1, false, stream);
    }

    if (n > 1) {
        const int pairs = n - 1;
        ensure_prompt_tok_cap(pairs);
        CUDA_CHECK(cudaMemcpyAsync(dev_prompt_toks_, tokens.data() + 1,
                                   static_cast<std::size_t>(pairs) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream));
        if (rt_.weights().embed_on_host) {
            const int chunk_cap = std::min(pairs, k_max_step_rows);
            for (int off = 0; off < pairs; off += chunk_cap) {
                const int cur = std::min(chunk_cap, pairs - off);
                nn::Ctx ec = nn::Ctx::over(rt_.state().decode_scratch.data(),
                                           rt_.state().decode_scratch.capacity_bytes(), stream);
                nn::Embedding{rt_.weights().embed, nullptr, &rt_.paths(), m.rms_norm_eps}
                    .forward_host(
                        ec, tokens.subspan(static_cast<std::size_t>(1 + off), static_cast<std::size_t>(cur)),
                        nn::Tensor<__nv_bfloat16>{rt_.state().dev_embed_stage, cur, m.hidden});
                feed_pairs(dev_prompt_toks_ + off,
                           h_ptr + static_cast<std::size_t>(off) * static_cast<std::size_t>(m.hidden),
                           cur, start_token_pos + off, cur > k_max_decode_m, stream);
            }
        } else {
            feed_pairs(dev_prompt_toks_, h_ptr, pairs, start_token_pos,
                       pairs > k_max_decode_m, stream);
        }
    }

    CUDA_CHECK(cudaMemcpyAsync(
        dev_last_h_,
        h_ptr + static_cast<std::size_t>(n - 1) * static_cast<std::size_t>(m.hidden), row_bytes,
        cudaMemcpyDeviceToDevice, stream));
    has_last_h_ = true;
}

void MtpDrafter::run_propose_chain(int32_t anchor_token, int base_kv_pos, int steps,
                                   float temperature, uint64_t seed, Stream stream) {
    if (steps <= 0 || !has_last_h_ || base_kv_pos + steps > max_ctx_) {
        *host_prop_count_ = 0;
        CUDA_CHECK(cudaMemcpyAsync(dev_prop_count_, host_prop_count_, sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream));
        return;
    }

    const ModelConfig& m = rt_.config();
    const std::size_t row_bytes = static_cast<std::size_t>(m.hidden) * sizeof(uint16_t);
    CUDA_CHECK(cudaMemcpyAsync(dev_step_h_[0], dev_last_h_, row_bytes, cudaMemcpyDeviceToDevice,
                               stream));
    *host_step_tok_ = anchor_token;
    CUDA_CHECK(cudaMemcpyAsync(dev_step_tok_, host_step_tok_, sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream));

    const bool use_graph = rt_.graphs_enabled() && !rt_.weights().embed_on_host &&
                           temperature <= 0.0f;
    const bool sparse = weights_->has_indexer && (base_kv_pos + steps > m.indexer_budget);

    if (use_graph) {
        for (int d = 0; d < steps; ++d) {
            host_step_pos_[2 * d] = static_cast<int64_t>(base_kv_pos + d);
            host_step_pos_[2 * d + 1] = static_cast<int64_t>(base_kv_pos + d);
        }
        CUDA_CHECK(cudaMemcpyAsync(dev_step_pos_, host_step_pos_,
                                   static_cast<std::size_t>(steps) * 2u * sizeof(int64_t),
                                   cudaMemcpyHostToDevice, stream));
        StepGraphKey key{};
        key.bucket_rows = 1;
        key.bucket_slots = 1;
        key.head_kind = rt_.state().pruned_unembed.ready ? StepHeadKind::pruned_argmax
                                                         : StepHeadKind::dense_logits;
        key.step_kind = StepKind::mtp_propose;
        key.flags = sparse ? static_cast<uint16_t>(k_step_mtp_sparse) : uint16_t{0};
        key.mtp_steps = static_cast<uint8_t>(steps);

        rt_.run_or_replay_step(key, [&](nn::Ctx& c) {
            for (int d = 0; d < steps; ++d) {
                const int32_t* tok_in = (d == 0) ? dev_step_tok_ : (dev_prop_tokens_ + d - 1);
                __nv_bfloat16* h_in = dev_step_h_[d & 1];
                __nv_bfloat16* h_out = dev_step_h_[(d + 1) & 1];
                emit_single_step(c, tok_in, h_in, 1, base_kv_pos + d, dev_step_pos_ + 2 * d, false,
                                 sparse, h_out,
                                 rt_.state().pruned_unembed.ready ? nullptr : dev_logits_,
                                 dev_prop_tokens_ + d, rt_.state().pruned_unembed.ready);
            }
        });
    } else {
        int32_t cur_tok = anchor_token;
        kernels::head::SamplerRng rng{seed, static_cast<uint64_t>(base_kv_pos)};
        for (int d = 0; d < steps; ++d) {
            if (rt_.weights().embed_on_host) {
                nn::Ctx ec = nn::Ctx::over(rt_.state().decode_scratch.data(),
                                           rt_.state().decode_scratch.capacity_bytes(), stream);
                nn::Embedding{rt_.weights().embed, nullptr, &rt_.paths(), m.rms_norm_eps}
                    .forward_host(ec, std::span<const int32_t>(&cur_tok, 1),
                                  nn::Tensor<__nv_bfloat16>{rt_.state().dev_embed_stage, 1,
                                                            m.hidden});
            }
            *host_step_tok_ = cur_tok;
            CUDA_CHECK(cudaMemcpyAsync(dev_step_tok_, host_step_tok_, sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream));
            nn::Ctx c = nn::Ctx::over(rt_.state().decode_scratch.data(),
                                      rt_.state().decode_scratch.capacity_bytes(), stream);
            const bool greedy = (temperature <= 0.0f);
            emit_single_step(c, dev_step_tok_, dev_step_h_[d & 1], 1, base_kv_pos + d, nullptr,
                             false, sparse, dev_step_h_[(d + 1) & 1],
                             (greedy && rt_.state().pruned_unembed.ready) ? nullptr : dev_logits_,
                             greedy ? (dev_prop_tokens_ + d) : nullptr,
                             greedy && rt_.state().pruned_unembed.ready);
            if (!greedy) {
                const State& st = rt_.state();
                const kernels::head::Workspace hws{st.head_scratch, st.head_scratch_bytes,
                                                   st.head_counters, st.head_counter_bytes};
                nn::Sampler samp{kernels::head::SamplingParams{
                    .temperature = temperature,
                    .top_k = 0,
                    .top_p = 1.0f,
                    .softcap = 0.0f,
                    .min_p = 0.0f,
                }};
                samp.sample(c, {dev_logits_, 1, m.vocab_size}, rng, dev_prop_tokens_ + d,
                            m.vocab_size, hws);
            }
            if (d + 1 < steps) {
                CUDA_CHECK(cudaMemcpyAsync(rt_.state().host_out_token_pinned, dev_prop_tokens_ + d,
                                           sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                cuda::sync_download(stream);
                cur_tok = *rt_.state().host_out_token_pinned;
            }
        }
    }

    *host_prop_count_ = steps;
    CUDA_CHECK(cudaMemcpyAsync(dev_prop_count_, host_prop_count_, sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream));
}

draft::Proposal MtpDrafter::propose(int32_t anchor_token, int token_pos, float temperature,
                                    uint64_t seed, Stream stream) {
    const int steps = std::min(active_steps_, max_ctx_ - token_pos);
    run_propose_chain(anchor_token, token_pos - 1, std::max(0, steps), temperature, seed, stream);
    draft::Proposal p{};
    p.tokens_dev = dev_prop_tokens_;
    p.count_dev = dev_prop_count_;
    p.max_tokens = std::max(0, steps);
    p.host_count = std::max(0, steps);
    return p;
}

draft::Proposal MtpDrafter::advance(std::span<const int32_t> verified_tokens,
                                    const int32_t* verified_tokens_dev,
                                    const uint16_t* verified_taps_bf16_dev, int first_verified_pos,
                                    float temperature, uint64_t seed, Stream stream) {
    const int n = static_cast<int>(verified_tokens.size());
    if (n <= 0) {
        draft::Proposal p{};
        p.tokens_dev = dev_prop_tokens_;
        p.count_dev = dev_prop_count_;
        p.max_tokens = 0;
        p.host_count = 0;
        return p;
    }

    finish_round(verified_tokens, verified_tokens_dev, verified_taps_bf16_dev, first_verified_pos,
                 stream);
    const int32_t anchor = verified_tokens.back();
    const int next_pos = first_verified_pos + n;
    return propose(anchor, next_pos, temperature, seed, stream);
}

void MtpDrafter::finish_round(std::span<const int32_t> accepted_tokens,
                              const int32_t* accepted_tokens_dev,
                              const uint16_t* verified_taps_bf16_dev, int first_accepted_pos,
                              Stream stream) {
    const int n = static_cast<int>(accepted_tokens.size());
    if (n <= 0) return;

    if (static_cast<int>(ctx_tokens_.size()) < first_accepted_pos + n) {
        ctx_tokens_.resize(static_cast<std::size_t>(first_accepted_pos + n), 0);
    }
    std::copy(accepted_tokens.begin(), accepted_tokens.end(),
              ctx_tokens_.begin() + static_cast<std::ptrdiff_t>(first_accepted_pos));

    if (verified_taps_bf16_dev == nullptr) return;

    const ModelConfig& m = rt_.config();
    const auto* h_ptr = reinterpret_cast<const __nv_bfloat16*>(verified_taps_bf16_dev);
    const std::size_t row_bytes = static_cast<std::size_t>(m.hidden) * sizeof(uint16_t);

    if (first_accepted_pos > 0 && has_last_h_) {
        const int32_t t0 = accepted_tokens[0];
        *host_step_tok_ = t0;
        CUDA_CHECK(cudaMemcpyAsync(dev_step_tok_, host_step_tok_, sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream));
        if (rt_.weights().embed_on_host) {
            nn::Ctx ec = nn::Ctx::over(rt_.state().decode_scratch.data(),
                                       rt_.state().decode_scratch.capacity_bytes(), stream);
            nn::Embedding{rt_.weights().embed, nullptr, &rt_.paths(), m.rms_norm_eps}.forward_host(
                ec, std::span<const int32_t>(host_step_tok_, 1),
                nn::Tensor<__nv_bfloat16>{rt_.state().dev_embed_stage, 1, m.hidden});
        }
        feed_pairs(dev_step_tok_, dev_last_h_, 1, first_accepted_pos - 1, false, stream);
    }

    if (n > 1) {
        const int pairs = n - 1;
        const int32_t* tok_src = accepted_tokens_dev != nullptr ? (accepted_tokens_dev + 1) : nullptr;
        if (tok_src == nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(dev_step_tok_, accepted_tokens.data() + 1,
                                       static_cast<std::size_t>(pairs) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream));
            tok_src = dev_step_tok_;
        }
        if (rt_.weights().embed_on_host) {
            nn::Ctx ec = nn::Ctx::over(rt_.state().decode_scratch.data(),
                                       rt_.state().decode_scratch.capacity_bytes(), stream);
            nn::Embedding{rt_.weights().embed, nullptr, &rt_.paths(), m.rms_norm_eps}.forward_host(
                ec, accepted_tokens.subspan(1, static_cast<std::size_t>(pairs)),
                nn::Tensor<__nv_bfloat16>{rt_.state().dev_embed_stage, pairs, m.hidden});
        }
        feed_pairs(tok_src, h_ptr, pairs, first_accepted_pos, false, stream);
    }

    CUDA_CHECK(cudaMemcpyAsync(
        dev_last_h_,
        h_ptr + static_cast<std::size_t>(n - 1) * static_cast<std::size_t>(m.hidden), row_bytes,
        cudaMemcpyDeviceToDevice, stream));
    has_last_h_ = true;
}

void MtpDrafter::save_checkpoint(Stream stream) {
    if (kv_total_bytes_ > 0) {
        if (ckpt_kv_arena_.capacity_bytes() < kv_total_bytes_) {
            ckpt_kv_arena_ = cuda::Arena(kv_total_bytes_);
        }
        CUDA_CHECK(cudaMemcpyAsync(ckpt_kv_arena_.data(), kv_arena_.data(), kv_total_bytes_,
                                   cudaMemcpyDeviceToDevice, stream));
    }
    const std::size_t row_bytes =
        static_cast<std::size_t>(rt_.config().hidden) * sizeof(uint16_t);
    CUDA_CHECK(cudaMemcpyAsync(dev_ckpt_last_h_, dev_last_h_, row_bytes, cudaMemcpyDeviceToDevice,
                               stream));
    ckpt_kv_pos_ = kv_pos_;
    ckpt_tokens_ = ctx_tokens_;
    ckpt_has_last_h_ = has_last_h_;
}

void MtpDrafter::restore_checkpoint(Stream stream) {
    if (ckpt_kv_arena_.data() != nullptr && kv_total_bytes_ > 0) {
        CUDA_CHECK(cudaMemcpyAsync(kv_arena_.data(), ckpt_kv_arena_.data(), kv_total_bytes_,
                                   cudaMemcpyDeviceToDevice, stream));
    }
    const std::size_t row_bytes =
        static_cast<std::size_t>(rt_.config().hidden) * sizeof(uint16_t);
    CUDA_CHECK(cudaMemcpyAsync(dev_last_h_, dev_ckpt_last_h_, row_bytes, cudaMemcpyDeviceToDevice,
                               stream));
    kv_pos_ = ckpt_kv_pos_;
    ctx_tokens_ = ckpt_tokens_;
    has_last_h_ = ckpt_has_last_h_;
}

std::vector<ConstDeviceSpan> MtpDrafter::checkpoint_read_spans() const {
    const std::size_t row_bytes =
        static_cast<std::size_t>(rt_.config().hidden) * sizeof(uint16_t);
    return {{kv_arena_.data(), kv_total_bytes_}, {dev_last_h_, row_bytes}};
}

std::vector<DeviceSpan> MtpDrafter::checkpoint_write_spans() {
    const std::size_t row_bytes =
        static_cast<std::size_t>(rt_.config().hidden) * sizeof(uint16_t);
    return {{kv_arena_.data(), kv_total_bytes_}, {dev_last_h_, row_bytes}};
}

bool MtpDrafter::can_adopt_checkpoint(std::span<const int32_t> ctx_tokens) const noexcept {
    return static_cast<int>(ctx_tokens.size()) <= max_ctx_;
}

bool MtpDrafter::adopt_checkpoint(std::span<const int32_t> ctx_tokens, Stream stream) {
    if (!can_adopt_checkpoint(ctx_tokens)) return false;
    ctx_tokens_.assign(ctx_tokens.begin(), ctx_tokens.end());
    kv_pos_ = std::max(0, static_cast<int>(ctx_tokens.size()) - 1);
    has_last_h_ = !ctx_tokens.empty();
    save_checkpoint(stream);
    return true;
}

}  // namespace seppia::models::nemochonk
