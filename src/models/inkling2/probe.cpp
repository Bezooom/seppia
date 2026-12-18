#include "models/inkling2/probe.h"

#include "models/common/footprint_helpers.h"
#include "models/common/probe_helpers.h"
#include "models/inkling2/arch.h"
#include "models/inkling2/names.h"
#include "models/inkling2/prompt.h"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace seppia::models::inkling2 {
namespace {

bool matches_arch(std::string_view lower_arch) noexcept {
    return lower_arch.find("inkling") != std::string_view::npos;
}

ModelConfig default_config() noexcept { return ModelConfig::inkling2_mini(); }

void parse_json(const JsonProbeView& view, ModelConfig& cfg) {
    cfg.loop_start = json_int(view.text, "loop_start", cfg.loop_start);
    cfg.loop_end = json_int(view.text, "loop_end", cfg.loop_end);
    cfg.loop_passes = json_int(view.text, "loop_passes", cfg.loop_passes);
}

void require_gguf_eq(std::string_view key, int got, int expected) {
    if (got != expected) {
        throw std::runtime_error("inkling2 gguf: unsupported " + std::string(key) + "=" +
                                 std::to_string(got) + " (expected " + std::to_string(expected) +
                                 ")");
    }
}

template <class T>
int read_uniform_vec(const std::vector<T>& vec, std::string_view key, int expected_len) {
    if (vec.empty() || (expected_len > 0 && static_cast<int>(vec.size()) != expected_len)) {
        throw std::runtime_error("inkling2 gguf: invalid " + std::string(key) + " array length " +
                                 std::to_string(vec.size()));
    }
    const T first = vec[0];
    for (std::size_t i = 1; i < vec.size(); ++i) {
        if (vec[i] != first) {
            throw std::runtime_error("inkling2 gguf: non-uniform per-layer " + std::string(key) +
                                     " is unsupported");
        }
    }
    if (!std::in_range<int>(first) || static_cast<int>(first) < 0) {
        throw std::runtime_error("inkling2 gguf: out-of-range " + std::string(key));
    }
    return static_cast<int>(first);
}

int read_uniform_layer_int(const gguf::File& file, std::string_view pfx, std::string_view suffix,
                           int expected_len, int fallback) {
    if (pfx.empty()) return fallback;
    const std::string key = std::string(pfx) + std::string(suffix);
    if (const gguf::Array* arr = file.kv_array(key)) {
        return std::visit(
            [&](const auto& vec) -> int {
                using Elem = typename std::decay_t<decltype(vec)>::value_type;
                if constexpr (std::is_integral_v<Elem> && !std::is_same_v<Elem, bool>) {
                    return read_uniform_vec(vec, key, expected_len);
                } else {
                    throw std::runtime_error("inkling2 gguf: " + key +
                                             " must be an integer or integer array");
                }
            },
            arr->data);
    }
    return gguf_int(file, pfx, suffix, fallback);
}

void validate_sliding_pattern(const gguf::File& file, std::string_view pfx) {
    if (pfx.empty()) return;
    const std::string key = std::string(pfx) + "attention.sliding_window_pattern";
    const gguf::Array* arr = file.kv_array(key);
    if (arr == nullptr) return;
    const auto* bits = std::get_if<std::vector<bool>>(&arr->data);
    if (bits == nullptr || static_cast<int>(bits->size()) != k_layers) {
        throw std::runtime_error("inkling2 gguf: invalid " + key);
    }
    for (int l = 0; l < k_layers; ++l) {
        if ((*bits)[static_cast<std::size_t>(l)] != !is_full_layer(l)) {
            throw std::runtime_error("inkling2 gguf: unsupported " + key + " at layer " +
                                     std::to_string(l));
        }
    }
}

void parse_gguf(const gguf::File& file, std::string_view pfx, ModelConfig& cfg) {
    const std::string_view arch = file.kv_string("general.architecture").value_or("");
    seppia::model::validate_gguf_arch(arch);

    cfg.q_heads = read_uniform_layer_int(file, pfx, "attention.head_count", cfg.num_layers,
                                         cfg.q_heads);
    cfg.kv_heads = read_uniform_layer_int(file, pfx, "attention.head_count_kv", cfg.num_layers,
                                          cfg.kv_heads);
    cfg.d_rel = gguf_int(file, pfx, "attention.relative_length", cfg.d_rel);
    cfg.rel_extent = gguf_int(file, pfx, "attention.relative_extent", cfg.rel_extent);
    cfg.loop_start = gguf_int(file, pfx, "loop.start", cfg.loop_start);
    cfg.loop_end = gguf_int(file, pfx, "loop.end", cfg.loop_end);
    cfg.loop_passes = gguf_int(file, pfx, "loop.count", cfg.loop_passes);
    cfg.gate_rank = gguf_int(file, pfx, "loop.gate_rank", cfg.gate_rank);

    const int kv_vocab = gguf_int(file, pfx, "vocab_size", 0);
    const int kv_unpadded = gguf_int(file, pfx, "vocab_size_unpadded", 0);
    if (kv_vocab > 0) cfg.vocab_padded = kv_vocab;
    if (kv_unpadded > 0) {
        cfg.vocab_size = kv_unpadded;
    } else if (kv_vocab > 0) {
        if (const auto* toks = file.kv_string_array("tokenizer.ggml.tokens");
            toks != nullptr && !toks->empty()) {
            cfg.vocab_size = static_cast<int>(toks->size());
        } else if (kv_vocab == k_vocab_padded) {
            cfg.vocab_size = k_vocab_unpadded;
        }
    }

    if (const auto varying = file.kv_bool(std::string(pfx) + "loop.varying");
        varying.has_value() && *varying) {
        throw std::runtime_error(
            "inkling2 gguf: variable looping (loop.varying=true) is unsupported");
    }

    const int v_len = gguf_int(file, pfx, "attention.value_length", cfg.head_dim);
    const int k_len_swa = gguf_int(file, pfx, "attention.key_length_swa", cfg.head_dim);
    const int v_len_swa = gguf_int(file, pfx, "attention.value_length_swa", cfg.head_dim);
    const int conv_k = gguf_int(file, pfx, "shortconv.l_cache", k_conv_k);
    const int block_layers = gguf_int(file, pfx, "attn_res.block_size", k_block_layers);

    require_gguf_eq("block_count", cfg.num_layers, k_layers);
    require_gguf_eq("embedding_length", cfg.hidden, k_hidden);
    require_gguf_eq("attention.head_count", cfg.q_heads, k_q_heads);
    require_gguf_eq("attention.head_count_kv", cfg.kv_heads, k_kv_heads);
    require_gguf_eq("attention.key_length", cfg.head_dim, k_head_dim);
    require_gguf_eq("attention.value_length", v_len, k_head_dim);
    require_gguf_eq("attention.key_length_swa", k_len_swa, k_head_dim);
    require_gguf_eq("attention.value_length_swa", v_len_swa, k_head_dim);
    require_gguf_eq("expert_feed_forward_length", cfg.inter_size, k_inter);
    require_gguf_eq("expert_count", cfg.experts, k_experts);
    require_gguf_eq("expert_used_count", cfg.top_k, k_top_k);
    require_gguf_eq("attention.relative_length", cfg.d_rel, k_d_rel);
    require_gguf_eq("attention.relative_extent", cfg.rel_extent, k_rel_extent);
    require_gguf_eq("attention.sliding_window", cfg.sliding_window, k_window);
    require_gguf_eq("shortconv.l_cache", conv_k, k_conv_k);
    require_gguf_eq("attn_res.block_size", block_layers, k_block_layers);
    require_gguf_eq("loop.start", cfg.loop_start, k_loop_start);
    require_gguf_eq("loop.end", cfg.loop_end, k_loop_end);
    require_gguf_eq("loop.count", cfg.loop_passes, k_loop_passes);
    require_gguf_eq("loop.gate_rank", cfg.gate_rank, k_gate_rank);
    require_gguf_eq("vocab_size_unpadded", cfg.vocab_size, k_vocab_unpadded);
    if (cfg.vocab_padded < cfg.vocab_size || cfg.vocab_padded > k_vocab_padded) {
        throw std::runtime_error("inkling2 gguf: unsupported vocab_size=" +
                                 std::to_string(cfg.vocab_padded) + " (expected " +
                                 std::to_string(k_vocab_unpadded) + ".." +
                                 std::to_string(k_vocab_padded) + ")");
    }
    validate_sliding_pattern(file, pfx);

    cfg.num_visits = cfg.num_layers + (cfg.loop_passes - 1) * (cfg.loop_end - cfg.loop_start);
    cfg.full_visits = k_full_visits;
    cfg.sliding_visits = k_sliding_visits;
    cfg.rope_kind = RopeKind::alibi_rel;
}

gpu::ModelFootprint probe_inkling2_footprint(const FootprintProbeInput& in) {
    const ModelConfig cfg = in.config.hidden > 0 ? in.config : default_config();
    gpu::ModelFootprint fp =
        probe_standard_footprint(in.model_path, cfg, in.profile, in.loras, in.vision_path,
                                 in.ple_path, in.drafter_path, in.has_drafter,
                                 in.use_pruned_unembed);
    fp.supports_nvme_experts = false;
    fill_gqa_kv_footprints(cfg, fp, kv::Format::k8v4, true);
    fp.has_slot_checkpoints = true;
    fp.bytes_per_checkpoint = std::size_t{32} << 20;
    return fp;
}

}  // namespace

void validate_gguf_metadata(const gguf::File& file) {
    const std::string arch(file.kv_string("general.architecture").value_or(""));
    ModelConfig cfg = default_config();
    const std::string pfx = arch.empty() ? std::string() : arch + ".";
    parse_common_gguf(file, pfx, cfg);
    parse_gguf(file, pfx, cfg);
}

const Family& family() noexcept {
    static constexpr Family k_family{
        .id = ArchFamily::inkling2,
        .name = "inkling2",
        .matches_arch = &matches_arch,
        .default_config = &default_config,
        .parse_json = &parse_json,
        .parse_gguf = &parse_gguf,
        .chat_dialect = &chat_dialect,
        .probe_footprint = &probe_inkling2_footprint,
    };
    return k_family;
}

}  // namespace seppia::models::inkling2
