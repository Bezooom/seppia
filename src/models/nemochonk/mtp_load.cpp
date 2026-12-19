#include "models/nemochonk/mtp.h"

#include "core/check.h"
#include "core/checkpoint.h"
#include "core/convert.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "kernels/dense/dense.h"
#include "models/common/exl3_load.h"
#include "models/common/weight_helpers.h"
#include "models/nemochonk/load.h"
#include "models/nemochonk/load_host.h"
#include "models/nemochonk/names.h"
#include "models/nemochonk/probe.h"

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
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
        if (*fmt == weights::DenseFormat::q8_0) {
            const std::size_t elems = checked_mul_bytes(
                static_cast<std::size_t>(rows), static_cast<std::size_t>(cols), "mtp q8_0 elems");
            const std::size_t n_blk = elems / 32u;
            SEPPIA_CHECK(raw.size() == n_blk * 34u,
                         "nemochonk::mtp: q8_0 byte size mismatch for " + ti.name);
            cuda::DeviceBuffer raw_tmp(raw.size());
            CUDA_CHECK(cudaMemcpyAsync(raw_tmp.data(), raw.data(), raw.size(),
                                       cudaMemcpyHostToDevice, stream));
            void* qs_dst = heap.alloc(elems, k_align);
            void* ds_dst = heap.alloc(n_blk * sizeof(uint16_t), k_align);
            kernels::dense::split_q8_0(raw_tmp.data(), n_blk, qs_dst, ds_dst, stream);
            cuda::sync_setup(stream);
            d.format = weights::DenseFormat::q8_0;
            d.data = qs_dst;
            d.scales = ds_dst;
            return d;
        }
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

    cuda::Uploader uploader(std::size_t{32} << 20);
    auto load_dense_into = [&](cuda::Heap& dst_heap, std::string_view canon,
                               std::initializer_list<std::string> fallbacks, int rows,
                               int cols) -> weights::Dense {
        if (const auto* ti = find_canon_or(canon, fallbacks); ti != nullptr) {
            return upload_dense_bf16_or_raw(dst_heap, *bundle, *ti, rows, cols, stream);
        }
        if (canon.ends_with(".weight")) {
            const std::string t_key =
                std::string(canon.substr(0, canon.size() - 7)) + ".trellis";
            if (const auto it = canon_to_raw.find(t_key); it != canon_to_raw.end()) {
                const std::string& raw = it->second;
                if (raw.ends_with(".trellis")) {
                    const std::string stem = raw.substr(0, raw.size() - 8);
                    auto alloc_dst = [&](std::size_t bytes) -> void* {
                        return dst_heap.alloc(bytes, k_align);
                    };
                    return model::exl3_load_dense(*bundle, uploader, alloc_dst, stream, stem, rows,
                                                  cols);
                }
            }
        }
        throw std::invalid_argument("nemochonk::mtp: missing dense tensor " + std::string(canon));
    };
    auto alloc_gpu = [&](std::size_t bytes) -> void* { return w->heap.alloc(bytes, k_align); };
    auto load_dense_or_exl3 = [&](std::string_view canon,
                                  std::initializer_list<std::string> fallbacks, int rows,
                                  int cols) -> weights::Dense {
        return load_dense_into(w->heap, canon, fallbacks, rows, cols);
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

    w->eh_proj = load_dense_or_exl3(
        "mtp.eh_proj.weight",
        {bp + "nextn.eh_proj.weight", mp + "eh_proj.weight", "language_model.mtp.eh_proj.weight",
         ml + "eh_proj.weight", lml + "eh_proj.weight", bp + "eh_proj.weight"},
        m.hidden, 2 * m.hidden);

    const auto* anorm_ti = find_canon_or(
        "mtp.blk.0.attn_norm.weight",
        {bp + "attn_norm.weight", ml + "attention_norm.weight",
         lml + "attention_norm.weight", mp + "attn_norm.weight"});
    SEPPIA_CHECK(anorm_ti != nullptr, "nemochonk::mtp: missing attn_norm.weight");
    w->attn_norm =
        upload_f32(w->heap, *bundle, *anorm_ti, static_cast<std::size_t>(m.hidden), stream);

    cuda::Heap dsa_tmp_heap = cuda::Heap::make_fallback();
    std::vector<std::pair<weights::Dense, bool>> dsa_projs;
    std::vector<std::vector<uint8_t>> dsa_scales;
    dsa_projs.emplace_back(
        load_dense_into(dsa_tmp_heap, "mtp.blk.0.attn_q.weight",
                        {bp + "attn_q.weight", ml + "attention.wq.weight",
                         lml + "attention.wq.weight", mp + "attn_q.weight"},
                        m.q_heads * m.head_dim, m.hidden),
        false);
    dsa_projs.emplace_back(
        load_dense_into(dsa_tmp_heap, "mtp.blk.0.attn_k.weight",
                        {bp + "attn_k.weight", ml + "attention.wk.weight",
                         lml + "attention.wk.weight", mp + "attn_k.weight"},
                        m.kv_heads * m.head_dim, m.hidden),
        false);
    dsa_projs.emplace_back(
        load_dense_into(dsa_tmp_heap, "mtp.blk.0.attn_v.weight",
                        {bp + "attn_v.weight", ml + "attention.wv.weight",
                         lml + "attention.wv.weight", mp + "attn_v.weight"},
                        m.kv_heads * m.head_dim, m.hidden),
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
            upload_dense_bf16_or_raw(dsa_tmp_heap, *bundle, *idx_k_ti, idx_d, m.hidden, stream),
            false);
        dsa_projs.emplace_back(
            upload_dense_bf16_or_raw(dsa_tmp_heap, *bundle, *idx_p_ti, idx_h, m.hidden, stream),
            false);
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
    cuda::sync_setup(stream);
    w->dsa.wo = load_dense_or_exl3("mtp.blk.0.attn_output.weight",
                                   {bp + "attn_output.weight", ml + "attention.wo.weight",
                                    lml + "attention.wo.weight", mp + "attn_output.weight"},
                                   m.hidden, m.q_heads * m.head_dim);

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

        const auto* rnorm_ti = find_canon_or(
            "mtp.blk.0.ffn_routed_norm.weight",
            {bp + "ffn_routed_norm.weight", ml + "feed_forward.routed_norm.weight",
             lml + "feed_forward.routed_norm.weight"});
        SEPPIA_CHECK(rnorm_ti != nullptr, "nemochonk::mtp: missing ffn_routed_norm.weight");
        w->moe.latent_down = load_dense_or_exl3(
            "mtp.blk.0.ffn_latent_down.weight",
            {bp + "ffn_latent_down.weight", ml + "feed_forward.fc1_latent_proj.weight",
             lml + "feed_forward.fc1_latent_proj.weight"},
            arch.moe_latent_dim, m.hidden);
        w->moe.latent_up = load_dense_or_exl3(
            "mtp.blk.0.ffn_latent_up.weight",
            {bp + "ffn_latent_up.weight", ml + "feed_forward.fc2_latent_proj.weight",
             lml + "feed_forward.fc2_latent_proj.weight"},
            m.hidden, arch.moe_latent_dim);
        w->moe.routed_norm = upload_f32(w->heap, *bundle, *rnorm_ti,
                                        static_cast<std::size_t>(arch.moe_latent_dim), stream);
        w->moe.shared_w1 = load_dense_or_exl3(
            "mtp.blk.0.ffn_up_shexp.weight",
            {bp + "ffn_up_shexp.weight", ml + "feed_forward.shared_experts.w1.weight",
             lml + "feed_forward.shared_experts.w1.weight"},
            arch.moe_inter_size, m.hidden);
        w->moe.shared_w2 = load_dense_or_exl3(
            "mtp.blk.0.ffn_down_shexp.weight",
            {bp + "ffn_down_shexp.weight", ml + "feed_forward.shared_experts.w2.weight",
             lml + "feed_forward.shared_experts.w2.weight"},
            m.hidden, arch.moe_inter_size);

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
        } else if (const auto it_e0 = canon_to_raw.find("mtp.blk.0.experts.0.w1.trellis");
                   it_e0 != canon_to_raw.end()) {
            const std::size_t e0_pos = it_e0->second.rfind("0.w1.trellis");
            SEPPIA_CHECK(e0_pos != std::string::npos,
                         "nemochonk::mtp: unexpected EXL3 expert stem " + it_e0->second);
            model::Exl3ExpertSlabRequest er{
                .prefix = it_e0->second.substr(0, e0_pos),
                .gate_name = {},
                .up_name = "w1",
                .down_name = "w2",
                .num_experts = m.experts,
                .inter = arch.moe_inter_size,
                .hidden = arch.moe_latent_dim,
                .on_host = false,
            };
            w->moe.experts = model::exl3_load_expert_slab(*bundle, uploader, alloc_gpu, stream, er);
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
        const int inter =
            (w1_ti != nullptr && w1_ti->shape.size() >= 2) ? static_cast<int>(w1_ti->shape[1])
                                                           : arch.dense_inter_size;
        w->dense_ffn.w1 = load_dense_or_exl3(
            "mtp.blk.0.ffn_up.weight",
            {bp + "ffn_up.weight", ml + "feed_forward.w1.weight",
             lml + "feed_forward.w1.weight", mp + "ffn_up.weight"},
            inter, m.hidden);
        w->dense_ffn.w2 = load_dense_or_exl3(
            "mtp.blk.0.ffn_down.weight",
            {bp + "ffn_down.weight", ml + "feed_forward.w2.weight",
             lml + "feed_forward.w2.weight", mp + "ffn_down.weight"},
            m.hidden, inter);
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

    if (!w->heap.is_fallback()) w->heap.trim();
    w->hash = math::hash_combine(rt.model_hash(), static_cast<uint64_t>(w->cfg.depth));
    return w;
}

}  // namespace seppia::models::nemochonk
