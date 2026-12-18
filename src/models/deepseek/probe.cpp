#include "models/deepseek/probe.h"

#include "core/check.h"
#include "core/checkpoint.h"
#include "core/gguf.h"
#include "core/os.h"
#include "models/common/footprint_helpers.h"
#include "models/common/probe_helpers.h"
#include "models/deepseek/prompt.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace seppia::models::deepseek {
namespace {

bool matches_arch(std::string_view lower_arch) noexcept {
    return lower_arch.find("deepseek_v41") != std::string_view::npos ||
           lower_arch.find("deepseekv41") != std::string_view::npos ||
           lower_arch.find("deepseek41") != std::string_view::npos;
}

ModelConfig family_default_config() noexcept { return default_config(); }

std::vector<int> json_int_array(const nlohmann::json& j, const char* key) {
    std::vector<int> out;
    const auto it = j.find(key);
    if (it == j.end()) return out;
    if (!it->is_array()) {
        throw std::invalid_argument(std::string("deepseek::probe: expected array for ") + key);
    }
    out.reserve(it->size());
    for (const auto& elem : *it) {
        if (!elem.is_number_integer()) {
            throw std::invalid_argument(std::string("deepseek::probe: non-integer in ") + key);
        }
        out.push_back(elem.get<int>());
    }
    return out;
}

void validate_schedule(const Schedule& s, int num_layers) {
    SEPPIA_CHECK(num_layers > 0, "deepseek::Schedule: num_layers must be > 0");
    SEPPIA_CHECK(static_cast<int>(s.compress_ratios.size()) == num_layers,
                 "deepseek::Schedule: compress_ratios length mismatch");
    SEPPIA_CHECK(static_cast<int>(s.kv_source_layer_ids.size()) == num_layers,
                 "deepseek::Schedule: kv_source_layer_ids length mismatch");
    SEPPIA_CHECK(static_cast<int>(s.index_source_layer_ids.size()) == num_layers,
                 "deepseek::Schedule: index_source_layer_ids length mismatch");
    for (int l = 0; l < num_layers; ++l) {
        const int r = s.compress_ratios[static_cast<std::size_t>(l)];
        SEPPIA_CHECK(r == 0 || r == 1 || r == 2, "deepseek::Schedule: invalid compress_ratio");
        const int kv_src = s.kv_source_layer_ids[static_cast<std::size_t>(l)];
        const int idx_src = s.index_source_layer_ids[static_cast<std::size_t>(l)];
        SEPPIA_CHECK(kv_src >= -1 && kv_src <= l, "deepseek::Schedule: invalid kv_source_layer_id");
        SEPPIA_CHECK(idx_src >= -1 && idx_src <= l,
                     "deepseek::Schedule: invalid index_source_layer_id");
    }
    for (int el : s.engram_layer_ids) {
        SEPPIA_CHECK(el >= 0 && el < num_layers, "deepseek::Schedule: invalid engram_layer_id");
    }
}

std::vector<int> expand_source_layer_list(std::span<const int> raw, int num_layers) {
    if (static_cast<int>(raw.size()) == num_layers) {
        return std::vector<int>(raw.begin(), raw.end());
    }
    std::vector<bool> is_src(static_cast<std::size_t>(num_layers), false);
    for (int id : raw) {
        if (id >= 0 && id < num_layers) is_src[static_cast<std::size_t>(id)] = true;
    }
    std::vector<int> out(static_cast<std::size_t>(num_layers), -1);
    int cur = -1;
    for (int l = 0; l < num_layers; ++l) {
        if (is_src[static_cast<std::size_t>(l)]) cur = l;
        out[static_cast<std::size_t>(l)] = cur;
    }
    return out;
}

std::vector<int> read_gguf_i32_arr(const gguf::File& file, std::string_view pfx,
                                   std::string_view suffix) {
    std::vector<int> out;
    const auto arr = gguf_u64_arr(file, pfx, suffix);
    out.reserve(arr.size());
    for (uint64_t v : arr) out.push_back(static_cast<int>(static_cast<int64_t>(v)));
    return out;
}

void parse_schedule_json(const nlohmann::json& root, const nlohmann::json& text, int num_layers,
                         Schedule& s) {
    s = Schedule::default_schedule(num_layers);
    if (text.contains("compress_ratios")) {
        auto cr = json_int_array(text, "compress_ratios");
        if (static_cast<int>(cr.size()) > num_layers) cr.resize(static_cast<std::size_t>(num_layers));
        s.compress_ratios = std::move(cr);
    }
    if (text.contains("kv_source_layer_ids")) {
        const auto raw = json_int_array(text, "kv_source_layer_ids");
        s.kv_source_layer_ids = expand_source_layer_list(raw, num_layers);
    } else if (text.contains("compress_ratios")) {
        s.kv_source_layer_ids.assign(static_cast<std::size_t>(num_layers), -1);
        int last_src = -1;
        for (int l = 0; l < num_layers; ++l) {
            if (l < static_cast<int>(s.compress_ratios.size()) &&
                s.compress_ratios[static_cast<std::size_t>(l)] > 0) {
                last_src = l;
            }
            s.kv_source_layer_ids[static_cast<std::size_t>(l)] = last_src;
        }
    }
    if (text.contains("index_source_layer_ids")) {
        const auto raw = json_int_array(text, "index_source_layer_ids");
        s.index_source_layer_ids = expand_source_layer_list(raw, num_layers);
    } else if (!text.contains("kv_source_layer_ids") && !text.contains("compress_ratios")) {
    } else {
        s.index_source_layer_ids = s.kv_source_layer_ids;
    }
    if (text.contains("engram_layer_ids")) {
        s.engram_layer_ids = json_int_array(text, "engram_layer_ids");
    }
    s.mtp_layers = json_int(text, "num_nextn_predict_layers", s.mtp_layers);
    s.mtp_experts = json_int(text, "mtp_num_routed_experts",
                             json_int(text, "mtp_experts", s.mtp_experts));
    s.mtp_top_k = json_int(text, "mtp_num_experts_per_tok",
                           json_int(text, "mtp_top_k", s.mtp_top_k));

    const nlohmann::json* vcfg = nullptr;
    if (auto it = root.find("vision_config"); it != root.end() && it->is_object()) vcfg = &(*it);
    else if (auto it2 = text.find("vision_config"); it2 != text.end() && it2->is_object()) {
        vcfg = &(*it2);
    }
    if (vcfg != nullptr) {
        s.vision.hidden_size = json_int(*vcfg, "hidden_size", s.vision.hidden_size);
        s.vision.num_layers = json_int(*vcfg, "num_hidden_layers", s.vision.num_layers);
        s.vision.num_heads = json_int(*vcfg, "num_attention_heads", s.vision.num_heads);
        s.vision.head_dim = s.vision.num_heads > 0 ? (s.vision.hidden_size / s.vision.num_heads)
                                                   : s.vision.head_dim;
        s.vision.intermediate_size =
            json_int(*vcfg, "intermediate_size", s.vision.intermediate_size);
        s.vision.patch_size = json_int(*vcfg, "patch_size", s.vision.patch_size);
        s.vision.merge_size = json_int(*vcfg, "spatial_merge_size", s.vision.merge_size);
        s.vision.rms_norm_eps = json_float(*vcfg, "rms_norm_eps", s.vision.rms_norm_eps);
        s.vision.rope_theta = json_float(*vcfg, "rope_theta", s.vision.rope_theta);
        s.vision.grid.tile_px = s.vision.patch_size * s.vision.merge_size;
    }
    validate_schedule(s, num_layers);
}

void parse_schedule_gguf(const gguf::File& file, std::string_view pfx, int num_layers,
                         Schedule& s) {
    s = Schedule::default_schedule(num_layers);
    auto cr = read_gguf_i32_arr(file, pfx, "attention.compress_ratios");
    if (cr.empty()) cr = read_gguf_i32_arr(file, pfx, "compress_ratios");
    if (!cr.empty()) {
        if (static_cast<int>(cr.size()) > num_layers) cr.resize(static_cast<std::size_t>(num_layers));
        s.compress_ratios = std::move(cr);
    }

    auto kv_raw = read_gguf_i32_arr(file, pfx, "attention.kv_source_layers");
    if (kv_raw.empty()) kv_raw = read_gguf_i32_arr(file, pfx, "kv_source_layer_ids");
    if (!kv_raw.empty()) {
        s.kv_source_layer_ids = expand_source_layer_list(kv_raw, num_layers);
    } else if (!s.compress_ratios.empty() &&
               static_cast<int>(s.compress_ratios.size()) == num_layers) {
        s.kv_source_layer_ids.assign(static_cast<std::size_t>(num_layers), -1);
        int last_src = -1;
        for (int l = 0; l < num_layers; ++l) {
            if (s.compress_ratios[static_cast<std::size_t>(l)] > 0) last_src = l;
            s.kv_source_layer_ids[static_cast<std::size_t>(l)] = last_src;
        }
    }

    auto idx_raw = read_gguf_i32_arr(file, pfx, "attention.indexer.source_layers");
    if (idx_raw.empty()) idx_raw = read_gguf_i32_arr(file, pfx, "attention.index_source_layers");
    if (idx_raw.empty()) idx_raw = read_gguf_i32_arr(file, pfx, "index_source_layer_ids");
    if (!idx_raw.empty()) {
        s.index_source_layer_ids = expand_source_layer_list(idx_raw, num_layers);
    } else if (!kv_raw.empty()) {
        s.index_source_layer_ids = s.kv_source_layer_ids;
    }

    auto eng_raw = read_gguf_i32_arr(file, pfx, "ple.layers");
    if (eng_raw.empty()) eng_raw = read_gguf_i32_arr(file, pfx, "engram.layers");
    if (eng_raw.empty()) eng_raw = read_gguf_i32_arr(file, pfx, "engram.layer_ids");
    if (!eng_raw.empty()) {
        s.engram_layer_ids = std::move(eng_raw);
    }

    const auto dspark_targets = read_gguf_i32_arr(file, pfx, "dspark.target_layers");
    const int default_mtp =
        !dspark_targets.empty() ? static_cast<int>(dspark_targets.size()) : s.mtp_layers;
    s.mtp_layers = gguf_int(file, pfx, "nextn_predict_layers", default_mtp);
    s.mtp_experts = gguf_int(file, pfx, "dspark.expert_count",
                             gguf_int(file, pfx, "mtp.expert_count", s.mtp_experts));
    s.mtp_top_k = gguf_int(file, pfx, "dspark.expert_used_count",
                           gguf_int(file, pfx, "mtp.expert_used_count", s.mtp_top_k));
    validate_schedule(s, num_layers);
}

void parse_json(const JsonProbeView& view, ModelConfig& cfg) {
    const nlohmann::json& root = view.root;
    const nlohmann::json& text = view.text;

    cfg.head_dim = json_int(text, "kv_lora_rank", json_int(text, "head_dim", cfg.head_dim));
    cfg.rotary_dim = json_int(text, "qk_rope_head_dim", cfg.rotary_dim);
    cfg.q_lora_rank = json_int(text, "q_lora_rank", cfg.q_lora_rank);
    cfg.o_lora_rank = json_int(text, "o_lora_rank", cfg.o_lora_rank);
    cfg.o_groups = json_int(text, "o_groups", cfg.o_groups);
    cfg.shared_inter_size =
        json_int(text, "shared_expert_intermediate_size",
                 json_int(text, "shared_intermediate_size", cfg.shared_inter_size));
    cfg.hc_count = json_int(text, "hc_count", cfg.hc_count);
    SEPPIA_CHECK(cfg.hc_count == k_hc_count,
                 "deepseek::probe: hc_count must be 4");
    cfg.hc_sinkhorn_iters = json_int(text, "hc_sinkhorn_iters", cfg.hc_sinkhorn_iters);
    cfg.hc_eps = json_float(text, "hc_eps", cfg.hc_eps);
    cfg.routed_scaling_factor =
        json_float(text, "routed_scaling_factor", cfg.routed_scaling_factor);
    cfg.swiglu_limit = json_float(text, "swiglu_limit", cfg.swiglu_limit);
    cfg.num_nextn_predict_layers =
        json_int(text, "num_nextn_predict_layers", cfg.num_nextn_predict_layers);
    cfg.has_mtp = cfg.num_nextn_predict_layers > 0;
    cfg.indexer_q_heads = json_int(text, "index_n_heads",
                                   json_int(text, "indexer_n_heads", cfg.indexer_q_heads));
    cfg.indexer_head_dim = json_int(text, "index_head_dim",
                                    json_int(text, "indexer_head_dim", cfg.indexer_head_dim));
    cfg.indexer_budget = json_int(text, "index_topk",
                                  json_int(text, "indexer_topk",
                                           json_int(text, "indexer_budget", cfg.indexer_budget)));
    cfg.candidate_block_size =
        json_int(text, "candidate_block_size", cfg.candidate_block_size);
    cfg.candidate_topk_blocks =
        json_int(text, "candidate_topk_blocks", cfg.candidate_topk_blocks);
    cfg.ple_vocab_base = json_int(text, "engram_vocab_base", cfg.ple_vocab_base);

    if (auto it = text.find("rope_scaling"); it != text.end() && it->is_object()) {
        cfg.yarn_factor = json_float(*it, "factor", cfg.yarn_factor);
        cfg.yarn_beta_fast = json_float(*it, "beta_fast", cfg.yarn_beta_fast);
        cfg.yarn_beta_slow = json_float(*it, "beta_slow", cfg.yarn_beta_slow);
        cfg.yarn_mscale = json_float(*it, "mscale", cfg.yarn_mscale);
        cfg.orig_max_pos =
            json_int(*it, "original_max_position_embeddings", cfg.orig_max_pos);
    }
    cfg.yarn_rope_theta = json_float(text, "yarn_rope_theta",
                                     json_float(text, "rope_theta_long", cfg.yarn_rope_theta));
    cfg.rope_theta = json_float(text, "local_rope_theta", cfg.rope_theta);

    cfg.has_vision = (root.contains("vision_config") && root["vision_config"].is_object()) ||
                     (text.contains("vision_config") && text["vision_config"].is_object());
    cfg.kv_heads = 1;
    cfg.rope_kind = RopeKind::interleaved;
    cfg.router_score = RouterScore::softplus_sqrt;
    cfg.vocab_padded = cfg.vocab_size;
    cfg.num_visits = cfg.num_layers;
    cfg.full_visits = cfg.num_layers;
    cfg.sliding_visits = 0;

    Schedule sched{};
    parse_schedule_json(root, text, cfg.num_layers, sched);
    cfg.kv_bytes_per_token_fp8 = sched.kv_bytes_per_token(false);
    cfg.kv_bytes_per_token_fp16 = sched.kv_bytes_per_token(true);
    if (!sched.engram_layer_ids.empty()) {
        cfg.ple_layer_idx = sched.engram_layer_ids[0];
    } else {
        cfg.ple_layer_idx = -1;
    }
}

void parse_gguf(const gguf::File& file, std::string_view pfx, ModelConfig& cfg) {
    const auto dspark_targets = read_gguf_i32_arr(file, pfx, "dspark.target_layers");
    const int default_nextn =
        !dspark_targets.empty() ? static_cast<int>(dspark_targets.size()) : cfg.num_nextn_predict_layers;
    const int nextn = gguf_int(file, pfx, "nextn_predict_layers", default_nextn);
    cfg.num_nextn_predict_layers = nextn;
    cfg.has_mtp = nextn > 0;
    cfg.head_dim = gguf_int(file, pfx, "attention.kv_lora_rank",
                            gguf_int(file, pfx, "attention.key_length", cfg.head_dim));
    cfg.rotary_dim = gguf_int(file, pfx, "rope.dimension_count", cfg.rotary_dim);
    cfg.q_lora_rank = gguf_int(file, pfx, "attention.q_lora_rank", cfg.q_lora_rank);
    cfg.o_lora_rank = gguf_int(file, pfx, "attention.output_lora_rank",
                               gguf_int(file, pfx, "attention.o_lora_rank", cfg.o_lora_rank));
    cfg.o_groups = gguf_int(file, pfx, "attention.output_group_count",
                            gguf_int(file, pfx, "attention.o_groups", cfg.o_groups));
    cfg.shared_inter_size =
        gguf_int(file, pfx, "expert_shared_feed_forward_length",
                 gguf_int(file, pfx, "expert_feed_forward_length", cfg.shared_inter_size));
    cfg.hc_count = gguf_int(file, pfx, "hyper_connection.count", cfg.hc_count);
    SEPPIA_CHECK(cfg.hc_count == k_hc_count, "deepseek::probe: hc_count must be 4");
    cfg.hc_sinkhorn_iters = gguf_int(
        file, pfx, "hyper_connection.sinkhorn_iterations",
        gguf_int(file, pfx, "hyper_connection.sinkhorn_iters", cfg.hc_sinkhorn_iters));
    cfg.hc_eps = gguf_float(file, pfx, "hyper_connection.epsilon", cfg.hc_eps);
    cfg.routed_scaling_factor =
        gguf_float(file, pfx, "expert_weights_scale", cfg.routed_scaling_factor);
    cfg.swiglu_limit = gguf_float(file, pfx, "feed_forward_limit", cfg.swiglu_limit);
    if (const gguf::Array* cl = file.kv_array(std::string(pfx) + "swiglu_clamp_exp"); cl != nullptr) {
        if (const auto* vf = std::get_if<std::vector<float>>(&cl->data); vf != nullptr && !vf->empty()) {
            cfg.swiglu_limit = (*vf)[0];
        }
    }
    cfg.indexer_q_heads = gguf_int(file, pfx, "attention.indexer.head_count", cfg.indexer_q_heads);
    cfg.indexer_head_dim =
        gguf_int(file, pfx, "attention.indexer.key_length", cfg.indexer_head_dim);
    cfg.indexer_budget = gguf_int(file, pfx, "attention.indexer.top_k", cfg.indexer_budget);
    cfg.candidate_block_size =
        gguf_int(file, pfx, "attention.indexer.candidate_block_size",
                 gguf_int(file, pfx, "candidate_block_size", cfg.candidate_block_size));
    cfg.candidate_topk_blocks =
        gguf_int(file, pfx, "attention.indexer.candidate_top_k_blocks",
                 gguf_int(file, pfx, "candidate_topk_blocks", cfg.candidate_topk_blocks));
    cfg.yarn_rope_theta =
        gguf_float(file, pfx, "attention.compress_rope_freq_base",
                   gguf_float(file, pfx, "rope.freq_base_long", cfg.yarn_rope_theta));
    cfg.yarn_factor = gguf_float(file, pfx, "rope.scaling.factor", cfg.yarn_factor);
    cfg.yarn_beta_fast = gguf_float(file, pfx, "rope.scaling.yarn_beta_fast", cfg.yarn_beta_fast);
    cfg.yarn_beta_slow = gguf_float(file, pfx, "rope.scaling.yarn_beta_slow", cfg.yarn_beta_slow);
    cfg.orig_max_pos = gguf_int(file, pfx, "rope.scaling.original_context_length", cfg.orig_max_pos);
    cfg.ple_ngram_size = gguf_int(file, pfx, "ple.ngram_size", cfg.ple_ngram_size);
    cfg.ple_heads_per_ngram = gguf_int(file, pfx, "ple.heads_per_ngram", cfg.ple_heads_per_ngram);
    const int ple_hdim =
        gguf_int(file, pfx, "embedding_length_per_layer_input", k_engram_head_dim);
    if (cfg.ple_ngram_size >= 2 && cfg.ple_heads_per_ngram > 0 && ple_hdim > 0) {
        cfg.ple_embed_dim = (cfg.ple_ngram_size - 1) * cfg.ple_heads_per_ngram * ple_hdim;
    }
    cfg.ple_vocab_base = gguf_int(file, pfx, "engram.vocab_size", cfg.ple_vocab_base);
    cfg.kv_heads = 1;
    cfg.rope_kind = RopeKind::interleaved;
    cfg.router_score = RouterScore::softplus_sqrt;
    cfg.vocab_padded = cfg.vocab_size;
    cfg.num_visits = cfg.num_layers;
    cfg.full_visits = cfg.num_layers;
    cfg.sliding_visits = 0;

    Schedule sched{};
    parse_schedule_gguf(file, pfx, cfg.num_layers, sched);
    cfg.kv_bytes_per_token_fp8 = sched.kv_bytes_per_token(false);
    cfg.kv_bytes_per_token_fp16 = sched.kv_bytes_per_token(true);
    if (!sched.engram_layer_ids.empty()) {
        cfg.ple_layer_idx = sched.engram_layer_ids[0];
    } else {
        cfg.ple_layer_idx = -1;
    }
}

}  // namespace

Schedule Schedule::default_schedule(int num_layers) {
    Schedule s{};
    s.compress_ratios.assign(static_cast<std::size_t>(num_layers), 0);
    s.kv_source_layer_ids.assign(static_cast<std::size_t>(num_layers), -1);
    s.index_source_layer_ids.assign(static_cast<std::size_t>(num_layers), -1);

    if (num_layers >= 21) {
        s.compress_ratios[2] = 2;
        s.compress_ratios[8] = 2;
        s.compress_ratios[14] = 2;
        s.compress_ratios[20] = 1;
        int cur_kv = -1;
        int cur_idx = -1;
        for (int l = 0; l < num_layers; ++l) {
            if (s.compress_ratios[static_cast<std::size_t>(l)] > 0) {
                cur_kv = l;
                cur_idx = l;
            } else if (l >= 24 && ((l - 20) % 4 == 0)) {
                cur_idx = l;
            }
            s.kv_source_layer_ids[static_cast<std::size_t>(l)] = cur_kv;
            s.index_source_layer_ids[static_cast<std::size_t>(l)] = cur_idx;
        }
        s.engram_layer_ids = {1, 14};
    } else {
        for (int l = 0; l < num_layers; ++l) {
            if (l == 0) {
                s.compress_ratios[0] = 0;
                s.kv_source_layer_ids[0] = -1;
                s.index_source_layer_ids[0] = -1;
            } else if (l == 1) {
                s.compress_ratios[1] = 2;
                s.kv_source_layer_ids[1] = 1;
                s.index_source_layer_ids[1] = 1;
            } else if (l == num_layers - 1) {
                s.compress_ratios[static_cast<std::size_t>(l)] = 1;
                s.kv_source_layer_ids[static_cast<std::size_t>(l)] = l;
                s.index_source_layer_ids[static_cast<std::size_t>(l)] = l;
            } else {
                s.kv_source_layer_ids[static_cast<std::size_t>(l)] = 1;
                s.index_source_layer_ids[static_cast<std::size_t>(l)] = 1;
            }
        }
        if (num_layers > 1) s.engram_layer_ids = {1};
    }
    return s;
}

Schedule Schedule::from_model_path(const std::filesystem::path& model_path,
                                   const ModelConfig& cfg) {
    const std::filesystem::path resolved = checkpoint::resolve_model_path(model_path);
    Schedule s{};
    if (checkpoint::is_gguf_file(resolved)) {
        const gguf::File file(resolved);
        const std::string arch(file.kv_string("general.architecture").value_or("deepseek41"));
        parse_schedule_gguf(file, arch + ".", cfg.num_layers, s);
        return s;
    }
    const std::filesystem::path dir =
        std::filesystem::is_directory(resolved) ? resolved : resolved.parent_path();
    const std::filesystem::path cfg_path = dir / "config.json";
    if (std::filesystem::is_regular_file(cfg_path)) {
        std::ifstream f(cfg_path);
        if (!f) {
            throw std::runtime_error("deepseek::Schedule: cannot open " + os::path_utf8(cfg_path));
        }
        const nlohmann::json root = nlohmann::json::parse(f);
        const nlohmann::json& text =
            (root.contains("text_config") && root["text_config"].is_object()) ? root["text_config"]
                                                                              : root;
        parse_schedule_json(root, text, cfg.num_layers, s);
        return s;
    }
    return Schedule::default_schedule(cfg.num_layers);
}

int Schedule::kv_source_of(int layer) const noexcept {
    if (layer < 0 || layer >= static_cast<int>(kv_source_layer_ids.size())) return -1;
    return kv_source_layer_ids[static_cast<std::size_t>(layer)];
}

int Schedule::index_source_of(int layer) const noexcept {
    if (layer < 0 || layer >= static_cast<int>(index_source_layer_ids.size())) return -1;
    return index_source_layer_ids[static_cast<std::size_t>(layer)];
}

int Schedule::compress_ratio_of(int layer) const noexcept {
    if (layer < 0 || layer >= static_cast<int>(compress_ratios.size())) return 0;
    return compress_ratios[static_cast<std::size_t>(layer)];
}

bool Schedule::is_kv_source(int layer) const noexcept {
    return compress_ratio_of(layer) > 0 && kv_source_of(layer) == layer;
}

bool Schedule::is_index_source(int layer) const noexcept {
    return layer >= 0 && index_source_of(layer) == layer;
}

bool Schedule::is_engram_layer(int layer) const noexcept {
    return std::find(engram_layer_ids.begin(), engram_layer_ids.end(), layer) !=
           engram_layer_ids.end();
}

int Schedule::kv_source_slot(int layer) const noexcept {
    const int src = kv_source_of(layer);
    if (src < 0) return -1;
    int slot = 0;
    for (int l = 0; l < static_cast<int>(compress_ratios.size()); ++l) {
        if (is_kv_source(l)) {
            if (l == src) return slot;
            ++slot;
        }
    }
    return -1;
}

int Schedule::kv_bytes_per_token(bool fp16) const noexcept {
    const int row_total = fp16 ? (1024 + 256) : (288 + 80);
    int total = 0;
    for (int l = 0; l < static_cast<int>(compress_ratios.size()); ++l) {
        if (!is_kv_source(l)) continue;
        const int r = compress_ratios[static_cast<std::size_t>(l)];
        total += row_total / r;
    }
    return total > 0 ? total : (fp16 ? k_kv_bytes_fp16 : k_kv_bytes_fp8);
}

gpu::ModelFootprint probe_deepseek_footprint(const FootprintProbeInput& in) {
    gpu::ModelFootprint fp = probe_standard_footprint(in.model_path, in.config, in.profile,
                                                      in.loras, in.vision_path, in.ple_path,
                                                      in.drafter_path, in.has_drafter,
                                                      in.use_pruned_unembed);
    fp.supports_nvme_experts = true;
    if (!in.model_path.empty()) {
        std::vector<std::filesystem::path> extras;
        if (in.ple_path.has_value() && !in.ple_path->empty()) extras.push_back(*in.ple_path);
        const checkpoint::Bundle bundle(in.model_path, extras);
        std::size_t host_table_bytes = 0;
        for (const std::string_view name : bundle.names()) {
            if (name.find("engram_embd") != std::string_view::npos ||
                name.find("engram_table") != std::string_view::npos ||
                name.find("engram.table") != std::string_view::npos) {
                if (const checkpoint::TensorInfo* ti = bundle.find(name); ti != nullptr) {
                    const std::size_t b = storage_tensor_bytes(*ti, in.profile.precision.dense);
                    host_table_bytes += ti->bytes;
                    fp.static_dense_bytes =
                        fp.static_dense_bytes > b ? (fp.static_dense_bytes - b) : 0;
                }
            }
        }
        fp.aux_mmap_bytes += host_table_bytes;
    }
    const Schedule sched = Schedule::from_model_path(in.model_path, in.config);
    const std::size_t bpt_fp8 = static_cast<std::size_t>(sched.kv_bytes_per_token(false));
    const std::size_t bpt_fp16 = static_cast<std::size_t>(sched.kv_bytes_per_token(true));
    const std::size_t ring_fp8 =
        static_cast<std::size_t>(in.config.num_layers) * k_window_ring_slots * 528u;
    const std::size_t ring_fp16 =
        static_cast<std::size_t>(in.config.num_layers) * k_window_ring_slots * 1024u;
    fp.default_kv_format = kv::Format::fp8;
    for (std::size_t i = 0; i < kv::k_format_count; ++i) {
        const auto fmt = static_cast<kv::Format>(i);
        const bool is_16 = (fmt == kv::Format::bf16);
        const bool supported = is_16 || fmt == kv::Format::fp8;
        fp.kv_fallback[i] = is_16 ? kv::Format::bf16 : kv::Format::fp8;
        fp.kv_by_format[i] = supported
                                 ? gpu::KvFormatFootprint{
                                       .page_tokens = 16,
                                       .bytes_per_page = (is_16 ? bpt_fp16 : bpt_fp8) * 16u,
                                       .fixed_bytes = is_16 ? ring_fp16 : ring_fp8,
                                   }
                                 : gpu::KvFormatFootprint{};
    }
    return fp;
}

const Family& family() noexcept {
    static constexpr Family k_family{
        .id = ArchFamily::deepseek,
        .name = "deepseek",
        .matches_arch = &matches_arch,
        .default_config = &family_default_config,
        .parse_json = &parse_json,
        .parse_gguf = &parse_gguf,
        .chat_dialect = &chat_dialect,
        .probe_footprint = &probe_deepseek_footprint,
    };
    return k_family;
}

}  // namespace seppia::models::deepseek
