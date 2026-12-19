#include "models/qwen35/internal.h"
#include "models/qwen35/mtp.h"

#include "core/check.h"
#include "core/checkpoint.h"
#include "core/convert.h"
#include "core/cuda_check.h"
#include "core/log.h"
#include "core/math.h"
#include "core/os.h"
#include "core/perf.h"
#include "core/uploader.h"
#include "kernels/common/s8tc_moe_layout.h"
#include "kernels/dense/dense.h"
#include "kernels/moe/cache.h"
#include "kernels/moe/moe.h"
#include "lora/lora.h"
#include "models/common/nvfp4_reorder.h"
#include "models/common/stage.h"
#include "models/common/weight_layout.h"
#include "nn/moe.h"
#include "weights/repack_moe.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace seppia::models::qwen35 {
namespace {

using seppia::weights::is_float_storage;

constexpr double k_mib_bytes = 1048576.0;
constexpr std::size_t k_quant_stage_cap_bytes = std::size_t{96} << 20;
constexpr std::size_t k_nvfp4_chunk_bytes = std::size_t{32} << 20;

struct Fp8BlockPlanes {
    std::size_t gate_w_bytes = 0;
    std::size_t gate_sc_bytes = 0;
    std::size_t down_w_bytes = 0;
    std::size_t down_sc_bytes = 0;
    std::size_t w13_total_bytes = 0;
    std::size_t w13_scale_total_bytes = 0;
    std::size_t w2_total_bytes = 0;
    std::size_t w2_scale_total_bytes = 0;
};

constexpr Fp8BlockPlanes measure_fp8_block_planes(int num_experts, int inter, int hidden) noexcept {
    Fp8BlockPlanes p{};
    if (num_experts <= 0 || inter <= 0 || hidden <= 0 || (inter % 128) != 0 ||
        (hidden % 128) != 0) {
        return p;
    }
    const auto e = static_cast<std::size_t>(num_experts);
    const auto i = static_cast<std::size_t>(inter);
    const auto h = static_cast<std::size_t>(hidden);
    p.gate_w_bytes = i * h;
    p.gate_sc_bytes = (i / 128u) * (h / 128u) * sizeof(float);
    p.down_w_bytes = h * i;
    p.down_sc_bytes = (h / 128u) * (i / 128u) * sizeof(float);
    p.w13_total_bytes = e * 2u * p.gate_w_bytes;
    p.w13_scale_total_bytes = e * 2u * p.gate_sc_bytes;
    p.w2_total_bytes = e * p.down_w_bytes;
    p.w2_scale_total_bytes = e * p.down_sc_bytes;
    return p;
}

std::string detect_hf_prefix(const checkpoint::Bundle& b) {
    if (b.contains("model.language_model.embed_tokens.weight") ||
        b.contains("model.language_model.layers.0.input_layernorm.weight")) {
        return "model.language_model.";
    }
    if (b.contains("model.embed_tokens.weight") ||
        b.contains("model.layers.0.input_layernorm.weight")) {
        return "model.";
    }
    return {};
}

gpu::LayerExpertPlan layer_expert_plan_for(const gpu::MemoryPlan& plan, int layer,
                                           int experts) noexcept {
    for (const gpu::LayerExpertPlan& lp : plan.expert_layers) {
        if (lp.layer == layer) return lp;
    }
    return gpu::LayerExpertPlan{.layer = layer, .primary_vram_slots = experts};
}

bool is_layer_spilled(const gpu::LayerExpertPlan& lp, int experts) noexcept {
    return lp.peer_vram_slots == 0 && lp.primary_vram_slots < experts;
}

bool is_layer_host_backed(const gpu::LayerExpertPlan& lp, int experts) noexcept {
    return lp.peer_vram_slots == 0 && (lp.primary_vram_slots < experts || lp.ram_slots > 0);
}

std::size_t pinned_bytes(const std::vector<cuda::PinnedHost>& pool, const void* dev) noexcept {
    if (dev == nullptr) return 0;
    for (const cuda::PinnedHost& m : pool) {
        if (m.device_ptr() == dev) return m.bytes();
    }
    return 0;
}

uint64_t hash_extra_files(uint64_t seed, std::span<const std::filesystem::path> extras,
                          std::span<const std::array<uint8_t, 32>> pack_ids) noexcept {
    uint64_t h = seed;
    for (const auto& p : extras) {
        const std::string s = os::path_utf8(p);
        h = math::fnv1a64(s, h);
    }
    for (const auto& id : pack_ids) {
        h = math::fnv1a64(id.data(), id.size(), h);
    }
    return h;
}

struct LoraAliasCtx {
    const checkpoint::Bundle* bundle = nullptr;
    bool is_gguf = false;
    std::string hf_prefix;
    std::string embed_name;
    std::string head_name;
    int num_layers = 0;
    int full_iv = 0;
    int q_rows = 0;
    int kv_rows = 0;
    int gdn_qkv_dim = 0;
    int gdn_v_heads = 0;
};

bool parse_layer_key(std::string_view key, int num_layers, int& out_layer,
                     std::string_view& out_part) noexcept {
    std::string_view rest;
    if (key.starts_with("blk.")) {
        rest = key.substr(4);
    } else if (key.starts_with("layers.")) {
        rest = key.substr(7);
    } else {
        return false;
    }
    const std::size_t dot = rest.find('.');
    if (dot == std::string_view::npos || dot == 0 || dot + 1 >= rest.size()) return false;
    int il = 0;
    for (std::size_t i = 0; i < dot; ++i) {
        const char ch = rest[i];
        if (ch < '0' || ch > '9') return false;
        il = il * 10 + (ch - '0');
        if (il >= num_layers) return false;
    }
    out_layer = il;
    out_part = rest.substr(dot + 1);
    return true;
}

std::optional<lora::Alias> resolve_lora_alias(const void* ctx, std::string_view raw_key) {
    const auto& m = *static_cast<const LoraAliasCtx*>(ctx);
    const std::string_view key = lora::strip_weight_suffix(raw_key);
    if (key == "lm_head" || key == "output") return lora::Alias{m.head_name, 0, false};
    if (key == "embed_tokens" || key == "token_embd") return lora::Alias{m.embed_name, 0, false};

    int il = 0;
    std::string_view part;
    if (!parse_layer_key(key, m.num_layers, il, part)) return std::nullopt;
    const std::string gp = "blk." + std::to_string(il) + ".";
    const std::string hp = m.hf_prefix + "layers." + std::to_string(il) + ".";
    auto target = [&](std::string_view g, std::string_view h) -> std::string {
        return m.is_gguf ? (gp + std::string(g)) : (hp + std::string(h));
    };

    if (is_full_layer(il, m.full_iv)) {
        const bool fused_qkv = m.is_gguf && m.bundle->contains(gp + "attn_qkv.weight");
        if (part == "attn_q" || part == "self_attn.q_proj") {
            return lora::Alias{fused_qkv ? (gp + "attn_qkv.weight")
                                         : target("attn_q.weight", "self_attn.q_proj.weight"),
                               0, false};
        }
        if (part == "attn_k" || part == "self_attn.k_proj") {
            return lora::Alias{fused_qkv ? (gp + "attn_qkv.weight")
                                         : target("attn_k.weight", "self_attn.k_proj.weight"),
                               fused_qkv ? m.q_rows : 0, false};
        }
        if (part == "attn_v" || part == "self_attn.v_proj") {
            return lora::Alias{fused_qkv ? (gp + "attn_qkv.weight")
                                         : target("attn_v.weight", "self_attn.v_proj.weight"),
                               fused_qkv ? (m.q_rows + m.kv_rows) : 0, false};
        }
        if (part == "attn_output" || part == "self_attn.o_proj") {
            return lora::Alias{target("attn_output.weight", "self_attn.o_proj.weight"), 0, false};
        }
    } else {
        const bool fused_qkv_z = m.is_gguf && m.bundle->contains(gp + "attn_qkv_gate.weight");
        const bool fused_ba = m.is_gguf && m.bundle->contains(gp + "ssm_beta_alpha.weight");
        if (part == "attn_qkv" || part == "linear_attn.in_proj_qkv") {
            return lora::Alias{fused_qkv_z
                                   ? (gp + "attn_qkv_gate.weight")
                                   : target("attn_qkv.weight", "linear_attn.in_proj_qkv.weight"),
                               0, false};
        }
        if (part == "attn_gate" || part == "linear_attn.in_proj_z") {
            return lora::Alias{fused_qkv_z
                                   ? (gp + "attn_qkv_gate.weight")
                                   : target("attn_gate.weight", "linear_attn.in_proj_z.weight"),
                               fused_qkv_z ? m.gdn_qkv_dim : 0, false};
        }
        if (part == "ssm_beta" || part == "linear_attn.in_proj_b") {
            return lora::Alias{fused_ba ? (gp + "ssm_beta_alpha.weight")
                                        : target("ssm_beta.weight", "linear_attn.in_proj_b.weight"),
                               0, false};
        }
        if (part == "ssm_alpha" || part == "linear_attn.in_proj_a") {
            return lora::Alias{fused_ba
                                   ? (gp + "ssm_beta_alpha.weight")
                                   : target("ssm_alpha.weight", "linear_attn.in_proj_a.weight"),
                               fused_ba ? m.gdn_v_heads : 0, false};
        }
        if (part == "ssm_out" || part == "linear_attn.out_proj") {
            return lora::Alias{target("ssm_out.weight", "linear_attn.out_proj.weight"), 0, false};
        }
    }
    if (part == "ffn_gate_shexp" || part == "mlp.shared_expert.gate_proj") {
        return lora::Alias{target("ffn_gate_shexp.weight", "mlp.shared_expert.gate_proj.weight"), 0,
                           false};
    }
    if (part == "ffn_up_shexp" || part == "mlp.shared_expert.up_proj") {
        return lora::Alias{target("ffn_up_shexp.weight", "mlp.shared_expert.up_proj.weight"), 0,
                           false};
    }
    if (part == "ffn_down_shexp" || part == "mlp.shared_expert.down_proj") {
        return lora::Alias{target("ffn_down_shexp.weight", "mlp.shared_expert.down_proj.weight"), 0,
                           false};
    }
    return std::nullopt;
}

void repack_moe_s8tc_layer(weights::Expert& ex, std::vector<cuda::PinnedHost>* moe_pinned,
                           std::vector<weights::MoeS8tcHostJob>* host_jobs, int experts, int inter,
                           int hidden, Stream stream) {
    auto repack_one = [&](const void* ptr, int rows, int cols, weights::ExpertFormat fmt,
                          weights::ExpertLayout& layout) {
        if (moe_pinned != nullptr && host_jobs != nullptr) {
            for (cuda::PinnedHost& pin : *moe_pinned) {
                if (pin.device_ptr() == ptr) {
                    host_jobs->push_back(
                        weights::MoeS8tcHostJob{pin.data(), experts, rows, cols, fmt});
                    layout = weights::ExpertLayout::s8tc_16x256;
                    return;
                }
            }
        }
        kernels::moe::repack_s8tc_inplace(const_cast<void*>(ptr), experts, rows, cols, fmt, stream);
        layout = weights::ExpertLayout::s8tc_16x256;
    };
    if (ex.w13 != nullptr &&
        kernels::supports_moe_s8tc_gate_up(ex.w13_format, ex.gate_up, inter, hidden)) {
        repack_one(ex.w13, 2 * inter, hidden, ex.w13_format, ex.w13_layout);
    }
    if (ex.w2 != nullptr && kernels::supports_moe_s8tc(ex.w2_format, hidden, inter)) {
        repack_one(ex.w2, hidden, inter, ex.w2_format, ex.w2_layout);
    }
}

std::vector<lora::Linear> collect_dense_linears(const LoraAliasCtx& m, const ModelConfig& model,
                                                bool embed_on_host) {
    std::vector<lora::Linear> out;
    const int hidden = model.hidden;
    const int sh_inter = model.shared_inter_size > 0 ? model.shared_inter_size : k_shared_inter;
    const int gdn_val_dim = m.gdn_v_heads * (model.gdn_head_dim > 0 ? model.gdn_head_dim : k_gdn_head_dim);
    auto add = [&](std::string name, int rows, int cols) {
        if (m.bundle->contains(name) ||
            (!m.is_gguf &&
             model::detect_ct_nvfp4(*m.bundle, lora::strip_weight_suffix(name)).has_value())) {
            out.push_back(lora::Linear{std::move(name), rows, cols});
        }
    };
    if (!embed_on_host) add(m.embed_name, model.vocab_size, hidden);
    if (m.head_name != m.embed_name) add(m.head_name, model.vocab_size, hidden);
    for (int il = 0; il < m.num_layers; ++il) {
        const std::string gp = "blk." + std::to_string(il) + ".";
        const std::string hp = m.hf_prefix + "layers." + std::to_string(il) + ".";
        if (is_full_layer(il, m.full_iv)) {
            if (m.is_gguf) {
                add(gp + "attn_qkv.weight", m.q_rows + 2 * m.kv_rows, hidden);
                add(gp + "attn_q.weight", m.q_rows, hidden);
                add(gp + "attn_k.weight", m.kv_rows, hidden);
                add(gp + "attn_v.weight", m.kv_rows, hidden);
                add(gp + "attn_output.weight", hidden, model.q_heads * model.head_dim);
            } else {
                add(hp + "self_attn.q_proj.weight", m.q_rows, hidden);
                add(hp + "self_attn.k_proj.weight", m.kv_rows, hidden);
                add(hp + "self_attn.v_proj.weight", m.kv_rows, hidden);
                add(hp + "self_attn.o_proj.weight", hidden, model.q_heads * model.head_dim);
            }
        } else if (m.is_gguf) {
            add(gp + "attn_qkv_gate.weight", m.gdn_qkv_dim + gdn_val_dim, hidden);
            add(gp + "attn_qkv.weight", m.gdn_qkv_dim, hidden);
            add(gp + "attn_gate.weight", gdn_val_dim, hidden);
            add(gp + "ssm_beta_alpha.weight", 2 * m.gdn_v_heads, hidden);
            add(gp + "ssm_beta.weight", m.gdn_v_heads, hidden);
            add(gp + "ssm_alpha.weight", m.gdn_v_heads, hidden);
            add(gp + "ssm_out.weight", hidden, gdn_val_dim);
        } else {
            add(hp + "linear_attn.in_proj_qkv.weight", m.gdn_qkv_dim, hidden);
            add(hp + "linear_attn.in_proj_z.weight", gdn_val_dim, hidden);
            add(hp + "linear_attn.in_proj_b.weight", m.gdn_v_heads, hidden);
            add(hp + "linear_attn.in_proj_a.weight", m.gdn_v_heads, hidden);
            add(hp + "linear_attn.out_proj.weight", hidden, gdn_val_dim);
        }
        if (m.is_gguf) {
            add(gp + "ffn_gate_shexp.weight", sh_inter, hidden);
            add(gp + "ffn_up_shexp.weight", sh_inter, hidden);
            add(gp + "ffn_down_shexp.weight", hidden, sh_inter);
        } else {
            add(hp + "mlp.shared_expert.gate_proj.weight", sh_inter, hidden);
            add(hp + "mlp.shared_expert.up_proj.weight", sh_inter, hidden);
            add(hp + "mlp.shared_expert.down_proj.weight", hidden, sh_inter);
        }
    }
    return out;
}

class WeightLoader {
  public:
    WeightLoader(const checkpoint::Bundle& bundle, cuda::Uploader& uploader, cuda::Heap& heap,
                 Stream stream, weights::DenseFormat target_dense, bool dense_fp8_repack,
                 const lora::Stack* lora_stack = nullptr)
        : bundle_(bundle),
          uploader_(uploader),
          heap_(heap),
          stream_(stream),
          target_dense_(target_dense),
          dense_fp8_repack_(dense_fp8_repack),
          is_gguf_(bundle.container() == weights::Container::gguf),
          hf_prefix_(is_gguf_ ? std::string{} : detect_hf_prefix(bundle)),
          lora_stack_(lora_stack) {}

    bool is_gguf() const noexcept { return is_gguf_; }
    const std::string& hf_prefix() const noexcept { return hf_prefix_; }
    const std::unordered_set<std::string>& lora_applied_targets() const noexcept {
        return lora_applied_;
    }
    int lora_tensors() const noexcept { return lora_tensors_; }
    std::size_t lora_bytes() const noexcept { return lora_bytes_; }

    bool has_lora(std::string_view name) const noexcept {
        return lora_stack_ != nullptr &&
               lora::has_entries(*lora_stack_, lora::Apply::fold, name);
    }

    void flush() {
        if (!pending_slices_.empty()) {
            uploader_.upload(
                std::span<const cuda::UploadSlice>(pending_slices_.data(), pending_slices_.size()),
                stream_);
            pending_slices_.clear();
        }
        if (!pending_host_.empty()) {
            uploader_.read_host_batch(
                std::span<const cuda::HostReadSlice>(pending_host_.data(), pending_host_.size()));
            pending_host_.clear();
        }
        host_stage_.flush(uploader_, stream_);
    }

    void release_scratch() {
        quant_stage_.reset();
        s8tc_stage_.reset();
        lora_wbf_stage_.reset();
        lora_raw_stage_.reset();
        lora_fac_stage_.reset();
        lora_fold_scratch_.reset();
        nvfp4_raw_.clear();
        nvfp4_raw_.shrink_to_fit();
        nvfp4_codes_.clear();
        nvfp4_codes_.shrink_to_fit();
        nvfp4_scales_.clear();
        nvfp4_scales_.shrink_to_fit();
    }

    void queue_slice(const checkpoint::TensorInfo& t, void* dst, std::size_t off = 0,
                     std::size_t len = 0) {
        const std::size_t bytes = (len == 0) ? t.bytes : len;
        pending_slices_.push_back(cuda::UploadSlice{
            t.mapped,
            t.file_offset + off,
            bytes,
            dst,
            t.mapped ? nullptr : (t.data ? (t.data + off) : nullptr),
        });
    }

    void queue_host_slice(const checkpoint::TensorInfo& t, void* dst, std::size_t off = 0,
                          std::size_t len = 0) {
        const std::size_t bytes = (len == 0) ? t.bytes : len;
        pending_host_.push_back(cuda::HostReadSlice{
            t.mapped,
            t.file_offset + off,
            bytes,
            dst,
            t.mapped ? nullptr : (t.data ? (t.data + off) : nullptr),
        });
    }

    void* raw_upload(const checkpoint::TensorInfo& t) {
        void* d = heap_.alloc(t.bytes, 256);
        queue_slice(t, d);
        return d;
    }

    const float* upload_f32(std::span<const float> vals) {
        return host_stage_.upload_f32(vals, heap_, uploader_, stream_);
    }

    const __nv_bfloat16* upload_bf16_from_f32(std::span<const float> vals) {
        return host_stage_.upload_bf16_from_f32<__nv_bfloat16>(vals, heap_, uploader_, stream_);
    }

    const float* norm_f32(std::string_view name, std::size_t expect_numel, bool add_one_hf) {
        std::vector<float> vals = bundle_.read_f32(name);
        SEPPIA_CHECK(expect_numel == 0 || vals.size() == expect_numel,
                     "qwen35 load: norm numel mismatch for " + std::string(name));
        if (add_one_hf && !is_gguf_) {
            for (float& v : vals) v += 1.0f;
        }
        return upload_f32(vals);
    }

    const __nv_bfloat16* bf16_matrix(std::string_view name, int rows, int cols) {
        const checkpoint::TensorInfo& t = bundle_.require(name);
        const std::size_t expect_elems = static_cast<std::size_t>(rows) * cols;
        if (t.storage == weights::Storage::bf16) {
            SEPPIA_CHECK(t.bytes == expect_elems * sizeof(uint16_t),
                         "qwen35 load: bf16 matrix size mismatch for " + std::string(name));
            return static_cast<const __nv_bfloat16*>(raw_upload(t));
        }
        const std::vector<float> vals = bundle_.read_f32(name);
        SEPPIA_CHECK(vals.size() == expect_elems,
                     "qwen35 load: bf16 matrix numel mismatch for " + std::string(name));
        return upload_bf16_from_f32(vals);
    }

    struct StackedPart {
        std::string_view name;
        int rows = 0;
    };

    bool can_stack_float(std::initializer_list<StackedPart> parts) const {
        for (const StackedPart& p : parts) {
            if (p.rows <= 0 || has_lora(p.name)) return false;
            const checkpoint::TensorInfo* ti = bundle_.find(p.name);
            if (ti == nullptr || !is_float_storage(ti->storage)) return false;
        }
        return parts.size() > 0;
    }

    weights::Dense load_stacked_float(std::initializer_list<StackedPart> parts, int cols,
                                      std::optional<weights::DenseFormat> force_fmt = std::nullopt) {
        int total_rows = 0;
        for (const StackedPart& p : parts) total_rows += p.rows;
        SEPPIA_CHECK(total_rows > 0 && cols > 0, "qwen35 load: invalid stacked float dims");
        const weights::DenseFormat req = force_fmt.value_or(target_dense_);
        const bool is_mxfp8 =
            (req == weights::DenseFormat::mxfp8) && total_rows >= 32 && (cols % 32) == 0;
        const bool quantize =
            is_mxfp8 || ((req == weights::DenseFormat::fp8 || req == weights::DenseFormat::int8) &&
                         total_rows >= 32 && (cols % 16) == 0);
        const std::size_t row_b = static_cast<std::size_t>(cols) * sizeof(uint16_t);
        const std::size_t elems =
            static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(cols);

        if (!quantize) {
            auto* d = static_cast<std::byte*>(heap_.alloc(elems * sizeof(uint16_t), 256));
            int r_off = 0;
            for (const StackedPart& p : parts) {
                const checkpoint::TensorInfo& ti = bundle_.require(p.name);
                std::byte* dst = d + static_cast<std::size_t>(r_off) * row_b;
                const std::size_t part_elems =
                    static_cast<std::size_t>(p.rows) * static_cast<std::size_t>(cols);
                if (ti.storage == weights::Storage::bf16) {
                    SEPPIA_CHECK(ti.bytes == part_elems * sizeof(uint16_t),
                                 "qwen35 load: stacked bf16 size mismatch for " +
                                     std::string(p.name));
                    queue_slice(ti, dst);
                } else {
                    const std::vector<float> vals = bundle_.read_f32(p.name);
                    SEPPIA_CHECK(vals.size() == part_elems,
                                 "qwen35 load: stacked float numel mismatch for " +
                                     std::string(p.name));
                    host_stage_.upload_bf16_to(dst, vals, uploader_, stream_);
                }
                r_off += p.rows;
            }
            return weights::Dense{d, nullptr, nullptr, nullptr, total_rows, cols, 0,
                                  weights::DenseFormat::bf16};
        }

        const std::size_t stage_bytes = elems * sizeof(uint16_t);
        cuda::DeviceBuffer temp_stage;
        void* stage_ptr = acquire_stage(quant_stage_, stage_bytes, k_quant_stage_cap_bytes, temp_stage);
        auto* base = static_cast<std::byte*>(stage_ptr);
        std::vector<cuda::UploadSlice> slices;
        slices.reserve(parts.size());
        int r_off = 0;
        for (const StackedPart& p : parts) {
            const checkpoint::TensorInfo& ti = bundle_.require(p.name);
            std::byte* dst = base + static_cast<std::size_t>(r_off) * row_b;
            const std::size_t part_elems =
                static_cast<std::size_t>(p.rows) * static_cast<std::size_t>(cols);
            if (ti.storage == weights::Storage::bf16) {
                SEPPIA_CHECK(ti.bytes == part_elems * sizeof(uint16_t),
                             "qwen35 load: stacked bf16 size mismatch for " + std::string(p.name));
                slices.push_back(cuda::UploadSlice{ti.mapped, ti.file_offset, ti.bytes, dst,
                                                   ti.mapped ? nullptr : ti.data});
            } else {
                const std::vector<float> vals = bundle_.read_f32(p.name);
                SEPPIA_CHECK(vals.size() == part_elems,
                             "qwen35 load: stacked quant numel mismatch for " +
                                 std::string(p.name));
                host_stage_.upload_bf16_to(dst, vals, uploader_, stream_);
            }
            r_off += p.rows;
        }
        if (!slices.empty()) {
            uploader_.upload(std::span<const cuda::UploadSlice>(slices.data(), slices.size()),
                             stream_);
        }
        host_stage_.flush(uploader_, stream_);

        if (is_mxfp8) {
            weights::Dense out = quantize_bf16_to_mxfp8(stage_ptr, total_rows, cols);
            if (temp_stage) cuda::sync_setup(stream_);
            return out;
        }
        void* q_dev = heap_.alloc(elems, 256);
        void* sc_dev = heap_.alloc(static_cast<std::size_t>(total_rows) * sizeof(float), 256);
        if (req == weights::DenseFormat::int8) {
            kernels::dense::quantize_int8_rows(stage_ptr, total_rows, cols, q_dev,
                                               static_cast<float*>(sc_dev), stream_);
        } else {
            kernels::dense::quantize_fp8_rows(stage_ptr, total_rows, cols, q_dev,
                                              static_cast<float*>(sc_dev), stream_);
        }
        if (temp_stage) cuda::sync_setup(stream_);
        return weights::Dense{q_dev, sc_dev, nullptr, nullptr, total_rows, cols, 0, req};
    }

    static std::size_t float_storage_elem_bytes(weights::Storage st) noexcept {
        if (st == weights::Storage::f32) return sizeof(float);
        if (st == weights::Storage::bf16 || st == weights::Storage::f16) return sizeof(uint16_t);
        return 0;
    }

    bool can_stack_fp8_block(std::initializer_list<StackedPart> parts, int cols) const {
        if (is_gguf_ || parts.size() == 0 || cols <= 0 || (cols % 128) != 0) return false;
        const std::size_t col_blocks = static_cast<std::size_t>(cols / 128);
        for (const StackedPart& p : parts) {
            if (p.rows <= 0 || (p.rows % 128) != 0 || has_lora(p.name)) return false;
            const checkpoint::TensorInfo* ti = bundle_.find(p.name);
            if (ti == nullptr || ti->storage != weights::Storage::fp8_e4m3) return false;
            if (ti->bytes != static_cast<std::size_t>(p.rows) * static_cast<std::size_t>(cols)) {
                return false;
            }
            const std::string sc_name = std::string(lora::strip_weight_suffix(p.name)) +
                                        ".weight_scale_inv";
            const checkpoint::TensorInfo* sc = bundle_.find(sc_name);
            if (sc == nullptr) return false;
            const std::size_t eb = float_storage_elem_bytes(sc->storage);
            if (eb == 0) return false;
            const std::size_t expect_sc = static_cast<std::size_t>(p.rows / 128) * col_blocks * eb;
            if (sc->bytes != expect_sc) return false;
        }
        return true;
    }

    weights::Dense load_stacked_fp8_block(std::initializer_list<StackedPart> parts, int cols) {
        int total_rows = 0;
        for (const StackedPart& p : parts) total_rows += p.rows;
        SEPPIA_CHECK(total_rows > 0 && cols > 0 && (total_rows % 128) == 0 && (cols % 128) == 0,
                     "qwen35 load: invalid stacked fp8_block dims");
        const std::size_t total_elems =
            static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(cols);
        const std::size_t col_blocks = static_cast<std::size_t>(cols / 128);
        if (wants_mxfp8_repack(total_rows, cols)) {
            std::vector<float> scales;
            scales.reserve(static_cast<std::size_t>(total_rows / 128) * col_blocks);
            for (const StackedPart& p : parts) {
                const std::string sc_name =
                    std::string(lora::strip_weight_suffix(p.name)) + ".weight_scale_inv";
                const std::vector<float> part_sc = bundle_.read_f32(sc_name);
                const std::size_t expect_elems = static_cast<std::size_t>(p.rows / 128) * col_blocks;
                SEPPIA_CHECK(part_sc.size() == expect_elems,
                             "qwen35 load: stacked fp8_block scale size mismatch for " +
                                 std::string(p.name));
                scales.insert(scales.end(), part_sc.begin(), part_sc.end());
            }
            return upload_fp8_to_mxfp8(parts, total_rows, cols, scales,
                                       weights::DenseFormat::fp8_block);
        }
        auto* dst_w = static_cast<std::byte*>(heap_.alloc(total_elems, 256));
        std::vector<float> scales;
        scales.reserve(static_cast<std::size_t>(total_rows / 128) * col_blocks);
        std::size_t w_off = 0;
        for (const StackedPart& p : parts) {
            const checkpoint::TensorInfo& tw = bundle_.require(p.name);
            const std::size_t part_bytes =
                static_cast<std::size_t>(p.rows) * static_cast<std::size_t>(cols);
            SEPPIA_CHECK(tw.storage == weights::Storage::fp8_e4m3 && tw.bytes == part_bytes,
                         "qwen35 load: stacked fp8_block size mismatch for " + std::string(p.name));
            queue_slice(tw, dst_w + w_off);
            w_off += part_bytes;
            const std::string sc_name = std::string(lora::strip_weight_suffix(p.name)) +
                                        ".weight_scale_inv";
            const std::vector<float> part_sc = bundle_.read_f32(sc_name);
            const std::size_t expect_elems = static_cast<std::size_t>(p.rows / 128) * col_blocks;
            SEPPIA_CHECK(part_sc.size() == expect_elems,
                         "qwen35 load: stacked fp8_block scale size mismatch for " +
                             std::string(p.name));
            scales.insert(scales.end(), part_sc.begin(), part_sc.end());
        }
        const float* dst_sc = upload_f32(scales);
        return weights::Dense{dst_w, dst_sc, nullptr, nullptr, total_rows, cols, 0,
                              weights::DenseFormat::fp8_block};
    }

    bool can_stack_fp8(std::initializer_list<StackedPart> parts, int cols) const {
        if (is_gguf_ || parts.size() == 0 || cols <= 0) return false;
        for (const StackedPart& p : parts) {
            if (p.rows <= 0 || has_lora(p.name)) return false;
            const checkpoint::TensorInfo* ti = bundle_.find(p.name);
            if (ti == nullptr || ti->storage != weights::Storage::fp8_e4m3) return false;
            const std::size_t expect_w = static_cast<std::size_t>(p.rows) * cols;
            if (ti->bytes != expect_w) return false;
            const std::string sc_name = std::string(lora::strip_weight_suffix(p.name)) +
                                        ".weight_scale";
            const checkpoint::TensorInfo* sc = bundle_.find(sc_name);
            if (sc == nullptr || !is_float_storage(sc->storage)) return false;
        }
        return true;
    }

    weights::Dense load_stacked_fp8(std::initializer_list<StackedPart> parts, int cols) {
        int total_rows = 0;
        for (const StackedPart& p : parts) total_rows += p.rows;
        SEPPIA_CHECK(total_rows > 0 && cols > 0, "qwen35 load: invalid stacked fp8 dims");
        const std::size_t total_elems =
            static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(cols);
        if (wants_mxfp8_repack(total_rows, cols)) {
            std::vector<float> row_scales;
            row_scales.reserve(static_cast<std::size_t>(total_rows));
            for (const StackedPart& p : parts) {
                const std::string sc_name =
                    std::string(lora::strip_weight_suffix(p.name)) + ".weight_scale";
                append_fp8_row_scales(sc_name, p.rows, p.name, row_scales);
            }
            return upload_fp8_to_mxfp8(parts, total_rows, cols, row_scales,
                                       weights::DenseFormat::fp8);
        }
        auto* dst_w = static_cast<std::byte*>(heap_.alloc(total_elems, 256));
        std::vector<float> row_scales;
        row_scales.reserve(static_cast<std::size_t>(total_rows));
        std::size_t w_off = 0;
        for (const StackedPart& p : parts) {
            const checkpoint::TensorInfo& tw = bundle_.require(p.name);
            const std::size_t part_bytes =
                static_cast<std::size_t>(p.rows) * static_cast<std::size_t>(cols);
            SEPPIA_CHECK(tw.storage == weights::Storage::fp8_e4m3 && tw.bytes == part_bytes,
                         "qwen35 load: stacked fp8 size mismatch for " + std::string(p.name));
            queue_slice(tw, dst_w + w_off);
            w_off += part_bytes;
            const std::string sc_name = std::string(lora::strip_weight_suffix(p.name)) +
                                        ".weight_scale";
            append_fp8_row_scales(sc_name, p.rows, p.name, row_scales);
        }
        const float* dst_sc = upload_f32(row_scales);
        return weights::Dense{dst_w, dst_sc, nullptr, nullptr, total_rows, cols, 0,
                              weights::DenseFormat::fp8};
    }

    weights::Dense dense(std::string_view name, int rows, int cols,
                         std::optional<weights::DenseFormat> force_fmt = std::nullopt,
                         bool allow_s8tc = true, bool allow_fp8_repack = true,
                         bool repack_nvfp4_to_fp8 = false) {
        if (has_lora(name)) {
            return dense_lora(name, rows, cols, force_fmt);
        }
        if (!is_gguf_) {
            const std::string_view stem = lora::strip_weight_suffix(name);
            if (!bundle_.contains(name)) {
                if (const auto ct = model::detect_ct_nvfp4(bundle_, stem); ct.has_value()) {
                    return load_nvfp4_dense(ct->weight_packed, ct->weight_scale,
                                            ct->weight_global_scale, rows, cols, true, name,
                                            repack_nvfp4_to_fp8);
                }
            } else {
                const std::string s(stem);
                const checkpoint::TensorInfo& ti = bundle_.require(name);
                if (ti.storage == weights::Storage::u8 && bundle_.contains(s + ".weight_scale") &&
                    bundle_.contains(s + ".weight_scale_2")) {
                    return load_nvfp4_dense(std::string(name), s + ".weight_scale",
                                            s + ".weight_scale_2", rows, cols, false, name,
                                            repack_nvfp4_to_fp8);
                }
                if (ti.storage == weights::Storage::fp8_e4m3 &&
                    bundle_.contains(s + ".weight_scale_inv")) {
                    return load_fp8_block_dense(ti, bundle_.require(s + ".weight_scale_inv"), rows,
                                                cols, name, force_fmt);
                }
                if (ti.storage == weights::Storage::fp8_e4m3 &&
                    bundle_.contains(s + ".weight_scale")) {
                    return load_fp8_dense(ti, s + ".weight_scale", rows, cols, name, force_fmt);
                }
            }
        }

        const checkpoint::TensorInfo& t = bundle_.require(name);
        if (!is_float_storage(t.storage)) {
            const auto fmt = model::storage_to_dense(t.storage);
            SEPPIA_CHECK(fmt.has_value(),
                         "qwen35 load: unsupported quantized dense format for " +
                             std::string(name));
            const std::array<std::pair<const checkpoint::TensorInfo*, int>, 1> part{
                std::pair{&t, rows}};
            if (dense_fp8_repack_ && allow_fp8_repack && force_fmt != weights::DenseFormat::bf16 &&
                weights::can_repack_dense_to_fp8(*fmt) && rows >= 32 && cols >= 16 &&
                (cols % 16) == 0) {
                if (const auto r = upload_fp8_repack(part, rows, cols, *fmt, t.bytes)) return *r;
            }
            if (allow_s8tc && kernels::dense::s8tc_matrix_bytes(*fmt, rows, cols) > 0) {
                if (const auto p = upload_s8tc(part, rows, cols, *fmt, t.bytes)) return *p;
            }
            if (*fmt == weights::DenseFormat::q8_0) {
                if (const auto s = upload_q8_split(part, rows, cols, t.bytes)) return *s;
            }
            return weights::Dense{raw_upload(t), nullptr, nullptr, nullptr, rows, cols, 0, *fmt};
        }
        return load_stacked_float({{name, rows}}, cols, force_fmt);
    }

    weights::Dense dense_stacked(std::initializer_list<StackedPart> spec, int cols,
                                 bool allow_raw_fallback = true, bool allow_fp8_repack = true) {
        if (spec.size() == 0) return {};
        std::vector<std::pair<const checkpoint::TensorInfo*, int>> parts;
        parts.reserve(spec.size());
        weights::Storage storage{};
        int total_rows = 0;
        std::size_t total_bytes = 0;
        for (const StackedPart& p : spec) {
            if (p.rows <= 0 || has_lora(p.name)) return {};
            const checkpoint::TensorInfo& ti = bundle_.require(p.name);
            if (is_float_storage(ti.storage)) return {};
            if (parts.empty()) {
                storage = ti.storage;
            } else if (ti.storage != storage) {
                return {};
            }
            parts.emplace_back(&ti, p.rows);
            total_rows += p.rows;
            total_bytes += ti.bytes;
        }
        const auto fmt = model::storage_to_dense(storage);
        if (!fmt.has_value()) return {};
        if (dense_fp8_repack_ && allow_fp8_repack && weights::can_repack_dense_to_fp8(*fmt) &&
            total_rows >= 32 && cols >= 16 && (cols % 16) == 0) {
            if (const auto r = upload_fp8_repack(parts, total_rows, cols, *fmt, total_bytes)) {
                return *r;
            }
        }
        if (kernels::dense::s8tc_matrix_bytes(*fmt, total_rows, cols) > 0) {
            if (const auto p = upload_s8tc(parts, total_rows, cols, *fmt, total_bytes)) return *p;
        }
        if (*fmt == weights::DenseFormat::q8_0) {
            if (const auto s = upload_q8_split(parts, total_rows, cols, total_bytes)) return *s;
        }
        if (!allow_raw_fallback) return {};
        auto* d = static_cast<std::byte*>(heap_.alloc(total_bytes, 256));
        std::size_t off = 0;
        for (const auto& [tp, rp] : parts) {
            (void)rp;
            queue_slice(*tp, d + off);
            off += tp->bytes;
        }
        return weights::Dense{d, nullptr, nullptr, nullptr, total_rows, cols, 0, *fmt};
    }

    weights::Expert experts_for_layer(int layer, int num_experts, int inter, int hidden,
                                      std::string_view hf_layer_prefix = {},
                                      std::vector<cuda::PinnedHost>* moe_pinned = nullptr,
                                      const void** out_w13_host = nullptr,
                                      const void** out_w2_host = nullptr) {
        weights::Expert ex{};
        ex.gate_up = weights::GateUpLayout::split;
        const bool on_host = moe_pinned != nullptr;

        auto alloc_host = [&](std::size_t bytes, std::string_view tag) -> cuda::PinnedHost& {
            std::string err;
            auto pinned = cuda::try_pin(bytes, cuda::k_default_pin_headroom_bytes, &err);
            void* dev = pinned ? pinned->device_ptr(&err) : nullptr;
            if (!pinned || dev == nullptr) {
                char hdr[256];
                std::snprintf(hdr, sizeof(hdr),
                              "qwen35 load: insufficient pinned host RAM for MoE offload "
                              "(layer %d, tensor '%.*s', requested %.1f MiB): ",
                              layer, static_cast<int>(tag.size()), tag.data(),
                              static_cast<double>(bytes) / k_mib_bytes);
                SEPPIA_CHECK(false, std::string(hdr) + (err.empty() ? "unknown error" : err));
            }
            moe_pinned->push_back(std::move(*pinned));
            return moe_pinned->back();
        };

        auto alloc_plane = [&](std::size_t bytes, std::string_view tag, const void*& dev_out,
                               const void** host_out = nullptr) -> std::byte* {
            if (on_host) {
                cuda::PinnedHost& m = alloc_host(bytes, tag);
                dev_out = m.device_ptr();
                if (host_out != nullptr) *host_out = m.data();
                return m.data();
            }
            auto* d = static_cast<std::byte*>(heap_.alloc(bytes, 256));
            dev_out = d;
            if (host_out != nullptr) *host_out = nullptr;
            return d;
        };

        auto queue_dst = [&](const checkpoint::TensorInfo& ti, std::byte* dst,
                             std::size_t off = 0, std::size_t len = 0) {
            if (on_host) queue_host_slice(ti, dst, off, len);
            else queue_slice(ti, dst, off, len);
        };

        auto load_single_3d = [&](const checkpoint::TensorInfo& t, int rows_per_exp, int cols,
                                  bool is_gate_up, const void*& out_w, const void*& out_sc,
                                  const float*& out_fac, weights::ExpertFormat& out_fmt,
                                  const void** host_ptr) {
            if (t.storage == weights::Storage::nvfp4_ggml) {
                const void* raw_ptr = model::read_cold_tensor(t, nvfp4_raw_, uploader_);
                std::vector<uint8_t> codes(static_cast<std::size_t>(num_experts) * rows_per_exp *
                                           (cols / 2));
                std::vector<uint8_t> scales(static_cast<std::size_t>(num_experts) * rows_per_exp *
                                            (cols / 16));
                if (is_gate_up) {
                    model::reorder_nvfp4_gate_up_experts(raw_ptr, num_experts, rows_per_exp / 2,
                                                         cols, codes.data(), scales.data());
                    ex.gate_up = weights::GateUpLayout::interleaved;
                } else {
                    model::reorder_nvfp4_down_experts(raw_ptr, num_experts, rows_per_exp, cols,
                                                      codes.data(), scales.data());
                }
                if (on_host) {
                    cuda::PinnedHost& mc = alloc_host(codes.size(), t.name + ".codes");
                    std::memcpy(mc.data(), codes.data(), codes.size());
                    cuda::PinnedHost& ms = alloc_host(scales.size(), t.name + ".scales");
                    std::memcpy(ms.data(), scales.data(), scales.size());
                    out_w = mc.device_ptr();
                    out_sc = ms.device_ptr();
                    if (host_ptr != nullptr) *host_ptr = mc.data();
                } else {
                    model::upload_pair(codes.data(), codes.size(), scales.data(), scales.size(),
                                       heap_, uploader_, stream_, out_w, out_sc);
                }
                std::vector<float> gguf_sc;
                std::string sc_name = t.name;
                if (const std::size_t pos = sc_name.rfind(".weight"); pos != std::string::npos) {
                    sc_name.replace(pos, 7, ".scale");
                }
                if (bundle_.contains(sc_name)) gguf_sc = bundle_.read_f32(sc_name);
                std::vector<float> factors(static_cast<std::size_t>(num_experts));
                model::resolve_nvfp4_factors(gguf_sc, num_experts, factors);
                out_fac = upload_f32(factors);
                out_fmt = weights::ExpertFormat::nvfp4;
                return;
            }
            if (t.storage == weights::Storage::fp8_e4m3) {
                const std::string sc_name = t.name + "_scale_inv";
                const checkpoint::TensorInfo& sc = bundle_.require(sc_name);
                std::byte* w_dst = alloc_plane(t.bytes, t.name, out_w, host_ptr);
                queue_dst(t, w_dst);
                if (sc.storage == weights::Storage::f32) {
                    std::byte* s_dst = alloc_plane(sc.bytes, sc.name, out_sc);
                    queue_dst(sc, s_dst);
                } else {
                    const std::vector<float> vals = bundle_.read_f32(sc.name);
                    const std::size_t sb = vals.size() * sizeof(float);
                    std::byte* s_dst = alloc_plane(sb, sc.name, out_sc);
                    if (on_host) {
                        std::memcpy(s_dst, vals.data(), sb);
                    } else {
                        const cuda::UploadSlice sl{nullptr, 0, sb, s_dst,
                                                   reinterpret_cast<const std::byte*>(vals.data())};
                        uploader_.upload(std::span<const cuda::UploadSlice>(&sl, 1), stream_);
                    }
                }
                out_fmt = weights::ExpertFormat::fp8_block;
                return;
            }
            if (is_float_storage(t.storage) && t.storage != weights::Storage::bf16) {
                const std::vector<float> vals = bundle_.read_f32(t.name);
                if (on_host) {
                    cuda::PinnedHost& m = alloc_host(vals.size() * sizeof(uint16_t), t.name);
                    auto* bf = reinterpret_cast<uint16_t*>(m.data());
                    for (std::size_t i = 0; i < vals.size(); ++i) bf[i] = f32_to_bf16(vals[i]);
                    out_w = m.device_ptr();
                    if (host_ptr != nullptr) *host_ptr = m.data();
                } else {
                    out_w = upload_bf16_from_f32(vals);
                }
                out_fmt = weights::ExpertFormat::bf16;
                return;
            }
            const auto fmt = model::storage_to_expert(t.storage);
            SEPPIA_CHECK(fmt.has_value(),
                         "qwen35 load: unsupported expert format for " + t.name);
            std::byte* dst = alloc_plane(t.bytes, t.name, out_w, host_ptr);
            queue_dst(t, dst);
            out_fmt = *fmt;
        };

        if (!is_gguf_) {
            const std::string pfx =
                hf_layer_prefix.empty()
                    ? (hf_prefix_ + "layers." + std::to_string(layer) + ".mlp.experts.")
                    : (std::string(hf_layer_prefix) + "mlp.experts.");
            if (bundle_.contains(pfx + "0.gate_proj.weight") &&
                bundle_.contains(pfx + "0.gate_proj.weight_scale_inv")) {
                return load_fp8_block_per_expert(pfx, num_experts, inter, hidden, on_host,
                                                 alloc_plane, queue_dst);
            }
            if (model::has_modelopt_nvfp4_experts(bundle_, pfx)) {
                return load_nvfp4_per_expert(pfx, num_experts, inter, hidden, on_host, alloc_plane,
                                             queue_dst, false);
            }
            if (model::detect_ct_nvfp4(bundle_, pfx + "0.gate_proj").has_value() &&
                model::detect_ct_nvfp4(bundle_, pfx + "0.up_proj").has_value() &&
                model::detect_ct_nvfp4(bundle_, pfx + "0.down_proj").has_value()) {
                return load_nvfp4_per_expert(pfx, num_experts, inter, hidden, on_host, alloc_plane,
                                             queue_dst, true);
            }
            if (bundle_.contains(pfx + "0.gate_proj.weight")) {
                return load_bf16_per_expert(pfx, num_experts, inter, hidden, alloc_plane,
                                            queue_dst);
            }
            const checkpoint::TensorInfo& w13 = bundle_.require(pfx + "gate_up_proj");
            const checkpoint::TensorInfo& w2 = bundle_.require(pfx + "down_proj");
            load_single_3d(w13, 2 * inter, hidden, true, ex.w13, ex.w13_scale, ex.w13_factor,
                           ex.w13_format, out_w13_host);
            load_single_3d(w2, hidden, inter, false, ex.w2, ex.w2_scale, ex.w2_factor,
                           ex.w2_format, out_w2_host);
            return ex;
        }

        const std::string pfx = "blk." + std::to_string(layer) + ".";
        if (const checkpoint::TensorInfo* merged = bundle_.find(pfx + "ffn_gate_up_exps.weight");
            merged != nullptr) {
            load_single_3d(*merged, 2 * inter, hidden, true, ex.w13, ex.w13_scale, ex.w13_factor,
                           ex.w13_format, out_w13_host);
        } else {
            const checkpoint::TensorInfo& wg = bundle_.require(pfx + "ffn_gate_exps.weight");
            const checkpoint::TensorInfo& wu = bundle_.require(pfx + "ffn_up_exps.weight");
            const auto fmt_opt = model::storage_to_expert(wg.storage);
            SEPPIA_CHECK(wg.storage == wu.storage && wg.bytes == wu.bytes && fmt_opt.has_value() &&
                             (wg.bytes % static_cast<std::size_t>(num_experts)) == 0,
                         "qwen35 load: mismatched separate gate/up GGUF expert tensors");
            const std::size_t exp_bytes = wg.bytes / static_cast<std::size_t>(num_experts);
            std::byte* dst = alloc_plane(wg.bytes + wu.bytes, wg.name + "+" + wu.name, ex.w13,
                                         out_w13_host);
            for (int e = 0; e < num_experts; ++e) {
                const std::size_t src_off = static_cast<std::size_t>(e) * exp_bytes;
                const std::size_t dst_off = static_cast<std::size_t>(e) * 2u * exp_bytes;
                queue_dst(wg, dst + dst_off, src_off, exp_bytes);
                queue_dst(wu, dst + dst_off + exp_bytes, src_off, exp_bytes);
            }
            ex.w13_format = *fmt_opt;
        }
        const checkpoint::TensorInfo& w2 = bundle_.require(pfx + "ffn_down_exps.weight");
        load_single_3d(w2, hidden, inter, false, ex.w2, ex.w2_scale, ex.w2_factor, ex.w2_format,
                       out_w2_host);
        return ex;
    }

  private:
    void* acquire_stage(cuda::DeviceBuffer& retained, std::size_t need_bytes, std::size_t cap_bytes,
                        cuda::DeviceBuffer& temp_out) {
        const std::size_t aligned = math::align_up(need_bytes, std::size_t{256});
        if (aligned > cap_bytes) {
            temp_out = cuda::DeviceBuffer(aligned);
            return temp_out.data();
        }
        if (retained.bytes() < aligned) {
            if (retained) cuda::sync_setup(stream_);
            retained = cuda::DeviceBuffer(aligned);
        }
        return retained.data();
    }

    void append_fp8_row_scales(std::string_view sc_name, int rows, std::string_view tag,
                               std::vector<float>& out) {
        const std::vector<float> sc = bundle_.read_f32(sc_name);
        if (sc.size() == 1u) {
            SEPPIA_CHECK(std::isfinite(sc[0]) && sc[0] >= 0.0f,
                         "qwen35 load: invalid fp8 scalar weight_scale for " + std::string(tag));
            out.insert(out.end(), static_cast<std::size_t>(rows), sc[0]);
            return;
        }
        SEPPIA_CHECK(sc.size() == static_cast<std::size_t>(rows),
                     "qwen35 load: fp8 weight_scale size mismatch for " + std::string(tag));
        for (float v : sc) {
            SEPPIA_CHECK(std::isfinite(v) && v >= 0.0f,
                         "qwen35 load: invalid fp8 row weight_scale for " + std::string(tag));
        }
        out.insert(out.end(), sc.begin(), sc.end());
    }

    bool wants_mxfp8_repack(int rows, int cols,
                            std::optional<weights::DenseFormat> force_fmt = std::nullopt) const
        noexcept {
        const weights::DenseFormat req = force_fmt.value_or(target_dense_);
        return req == weights::DenseFormat::mxfp8 && rows >= 32 && (cols % 32) == 0;
    }

    weights::Dense quantize_bf16_to_mxfp8(const void* bf16_ptr, int rows, int cols) {
        const std::size_t elems = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
        void* q_dev = heap_.alloc(elems, 256);
        void* sc_dev = heap_.alloc(elems / 32u, 256);
        const bool want_swz = rows >= 64 && (rows % 16) == 0 && cols >= 256;
        void* sc_swz =
            want_swz
                ? heap_.alloc(kernels::dense::mxfp8_swizzled_scale_bytes(rows, cols), 256)
                : nullptr;
        kernels::dense::quantize_mxfp8_rows(bf16_ptr, rows, rows, cols,
                                            static_cast<uint8_t*>(q_dev),
                                            static_cast<uint8_t*>(sc_dev),
                                            static_cast<uint8_t*>(sc_swz), stream_);
        weights::Dense out{q_dev, sc_dev, nullptr, nullptr, rows, cols, 0,
                           weights::DenseFormat::mxfp8};
        out.swizzled_scales = sc_swz;
        return out;
    }

    weights::Dense repack_fp8_stage_to_mxfp8(const weights::Dense& staged_src) {
        const std::size_t elems = static_cast<std::size_t>(staged_src.rows) *
                                  static_cast<std::size_t>(staged_src.cols);
        cuda::DeviceBuffer temp_bf16;
        void* bf16_ptr = acquire_stage(quant_stage_, elems * sizeof(uint16_t),
                                       k_quant_stage_cap_bytes, temp_bf16);
        kernels::dense::dequant_rows(staged_src, bf16_ptr, stream_);
        weights::Dense out = quantize_bf16_to_mxfp8(bf16_ptr, staged_src.rows, staged_src.cols);
        if (temp_bf16) cuda::sync_setup(stream_);
        return out;
    }

    weights::Dense upload_fp8_to_mxfp8(std::initializer_list<StackedPart> parts, int total_rows,
                                       int cols, std::span<const float> scales,
                                       weights::DenseFormat src_fmt) {
        const std::size_t total_elems =
            static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(cols);
        const std::size_t w_aligned = math::align_up(total_elems, std::size_t{256});
        const std::size_t sc_bytes = scales.size() * sizeof(float);
        cuda::DeviceBuffer temp_raw;
        auto* raw_base = static_cast<std::byte*>(
            acquire_stage(s8tc_stage_, w_aligned + sc_bytes, k_quant_stage_cap_bytes, temp_raw));
        std::vector<cuda::UploadSlice> slices;
        slices.reserve(parts.size() + 1u);
        std::size_t w_off = 0;
        for (const StackedPart& p : parts) {
            const checkpoint::TensorInfo& tw = bundle_.require(p.name);
            const std::size_t part_bytes =
                static_cast<std::size_t>(p.rows) * static_cast<std::size_t>(cols);
            SEPPIA_CHECK(tw.storage == weights::Storage::fp8_e4m3 && tw.bytes == part_bytes,
                         "qwen35 load: fp8 mxfp8-repack size mismatch for " + std::string(p.name));
            slices.push_back(cuda::UploadSlice{tw.mapped, tw.file_offset, tw.bytes,
                                               raw_base + w_off, tw.mapped ? nullptr : tw.data});
            w_off += part_bytes;
        }
        slices.push_back(cuda::UploadSlice{nullptr, 0, sc_bytes, raw_base + w_aligned,
                                           reinterpret_cast<const std::byte*>(scales.data())});
        uploader_.upload(slices, stream_);
        const weights::Dense staged{raw_base, raw_base + w_aligned, nullptr, nullptr, total_rows,
                                    cols, 0, src_fmt};
        weights::Dense out = repack_fp8_stage_to_mxfp8(staged);
        if (temp_raw) cuda::sync_setup(stream_);
        return out;
    }

    weights::Dense load_fp8_dense(const checkpoint::TensorInfo& tw, std::string_view sc_name,
                                  int rows, int cols, std::string_view name,
                                  std::optional<weights::DenseFormat> force_fmt = std::nullopt) {
        const std::size_t expect_w = static_cast<std::size_t>(rows) * cols;
        SEPPIA_CHECK(tw.bytes == expect_w,
                     "qwen35 load: fp8 dense size mismatch for " + std::string(name));
        std::vector<float> row_scales;
        row_scales.reserve(static_cast<std::size_t>(rows));
        append_fp8_row_scales(sc_name, rows, name, row_scales);
        if (wants_mxfp8_repack(rows, cols, force_fmt)) {
            return upload_fp8_to_mxfp8({{tw.name, rows}}, rows, cols, row_scales,
                                       weights::DenseFormat::fp8);
        }
        weights::Dense out{};
        out.data = raw_upload(tw);
        out.scales = upload_f32(row_scales);
        out.rows = rows;
        out.cols = cols;
        out.format = weights::DenseFormat::fp8;
        return out;
    }

    weights::Dense load_fp8_block_dense(
        const checkpoint::TensorInfo& tw, const checkpoint::TensorInfo& ts, int rows, int cols,
        std::string_view name, std::optional<weights::DenseFormat> force_fmt = std::nullopt) {
        const std::size_t expect_w = static_cast<std::size_t>(rows) * cols;
        const std::size_t expect_elems = static_cast<std::size_t>(math::ceil_div(rows, 128)) *
                                         static_cast<std::size_t>(math::ceil_div(cols, 128));
        const std::size_t eb = float_storage_elem_bytes(ts.storage);
        SEPPIA_CHECK(tw.bytes == expect_w && eb > 0 && ts.bytes == expect_elems * eb,
                     "qwen35 load: fp8_block dense size mismatch for " + std::string(name));
        if (wants_mxfp8_repack(rows, cols, force_fmt)) {
            const std::vector<float> vals = bundle_.read_f32(ts.name);
            SEPPIA_CHECK(vals.size() == expect_elems,
                         "qwen35 load: fp8_block scale numel mismatch for " + std::string(name));
            return upload_fp8_to_mxfp8({{tw.name, rows}}, rows, cols, vals,
                                       weights::DenseFormat::fp8_block);
        }
        weights::Dense out{};
        out.data = raw_upload(tw);
        if (ts.storage == weights::Storage::f32) {
            out.scales = raw_upload(ts);
        } else {
            const std::vector<float> vals = bundle_.read_f32(ts.name);
            SEPPIA_CHECK(vals.size() == expect_elems,
                         "qwen35 load: fp8_block scale numel mismatch for " + std::string(name));
            out.scales = upload_f32(vals);
        }
        out.rows = rows;
        out.cols = cols;
        out.format = weights::DenseFormat::fp8_block;
        return out;
    }

    weights::Dense stage_nvfp4_dense(const checkpoint::TensorInfo& tp,
                                     const checkpoint::TensorInfo& ts, int rows, int cols,
                                     float global_scale, cuda::DeviceBuffer& retained_stage,
                                     cuda::DeviceBuffer& temp_raw) {
        const std::size_t w_aligned = math::align_up(tp.bytes, std::size_t{256});
        const std::size_t raw_need = w_aligned + math::align_up(ts.bytes, std::size_t{256});
        auto* raw_base = static_cast<std::byte*>(
            acquire_stage(retained_stage, raw_need, k_quant_stage_cap_bytes, temp_raw));
        const std::array<cuda::UploadSlice, 2> slices{{
            {tp.mapped, tp.file_offset, tp.bytes, raw_base, tp.mapped ? nullptr : tp.data},
            {ts.mapped, ts.file_offset, ts.bytes, raw_base + w_aligned,
             ts.mapped ? nullptr : ts.data},
        }};
        uploader_.upload(slices, stream_);
        weights::Dense src{};
        src.data = raw_base;
        src.scales = raw_base + w_aligned;
        src.rows = rows;
        src.cols = cols;
        src.format = weights::DenseFormat::nvfp4;
        src.global_scale = global_scale;
        return src;
    }

    float validate_nvfp4_tensors(const std::string& w_name, const std::string& sc_name,
                                 const std::string& gs_name, int rows, int cols, bool invert_global,
                                 std::string_view tag, const checkpoint::TensorInfo*& out_tp,
                                 const checkpoint::TensorInfo*& out_ts) {
        SEPPIA_CHECK(rows > 0 && cols > 0 && (cols % 16) == 0,
                     "qwen35 load: nvfp4 dense requires cols % 16 == 0 for " + std::string(tag));
        const checkpoint::TensorInfo& tp = bundle_.require(w_name);
        const checkpoint::TensorInfo& ts = bundle_.require(sc_name);
        const std::size_t expect_w =
            static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / 2);
        const std::size_t expect_s =
            static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / 16);
        SEPPIA_CHECK(tp.bytes == expect_w && ts.bytes == expect_s,
                     "qwen35 load: nvfp4 dense size mismatch for " + std::string(tag));
        const std::vector<float> gs = bundle_.read_f32(gs_name);
        SEPPIA_CHECK(gs.size() == 1u && std::isfinite(gs[0]) && gs[0] > 0.0f,
                     "qwen35 load: invalid nvfp4 global scale for " + std::string(tag));
        out_tp = &tp;
        out_ts = &ts;
        return invert_global ? (1.0f / gs[0]) : gs[0];
    }

    weights::Dense load_nvfp4_dense(const std::string& w_name, const std::string& sc_name,
                                    const std::string& gs_name, int rows, int cols,
                                    bool invert_global, std::string_view tag,
                                    bool repack_to_fp8 = false) {
        const checkpoint::TensorInfo* tp = nullptr;
        const checkpoint::TensorInfo* ts = nullptr;
        const float global_scale =
            validate_nvfp4_tensors(w_name, sc_name, gs_name, rows, cols, invert_global, tag, tp, ts);
        if (repack_to_fp8 && rows >= 32 && (cols % 16) == 0) {
            const std::size_t elems = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
            cuda::DeviceBuffer temp_raw;
            const weights::Dense src = stage_nvfp4_dense(*tp, *ts, rows, cols, global_scale,
                                                         s8tc_stage_, temp_raw);
            void* fp8_w = heap_.alloc(elems, 256);
            void* fp8_sc = heap_.alloc(static_cast<std::size_t>(rows) * sizeof(float), 256);
            kernels::dense::dequant_fp8_rows(src, fp8_w, static_cast<float*>(fp8_sc), stream_);
            if (temp_raw) cuda::sync_setup(stream_);
            return weights::Dense{fp8_w, fp8_sc, nullptr, nullptr, rows, cols, 0,
                                  weights::DenseFormat::fp8};
        }
        weights::Dense out{};
        out.data = raw_upload(*tp);
        out.scales = raw_upload(*ts);
        out.rows = rows;
        out.cols = cols;
        out.format = weights::DenseFormat::nvfp4;
        out.global_scale = global_scale;
        return out;
    }

    void dequant_nvfp4_to_bf16(const std::string& w_name, const std::string& sc_name,
                               const std::string& gs_name, int rows, int cols, bool invert_global,
                               std::string_view tag, void* wbf_ptr, cuda::DeviceBuffer& temp_raw) {
        const checkpoint::TensorInfo* tp = nullptr;
        const checkpoint::TensorInfo* ts = nullptr;
        const float global_scale =
            validate_nvfp4_tensors(w_name, sc_name, gs_name, rows, cols, invert_global, tag, tp, ts);
        const weights::Dense src = stage_nvfp4_dense(*tp, *ts, rows, cols, global_scale,
                                                     lora_raw_stage_, temp_raw);
        kernels::dense::dequant_rows(src, wbf_ptr, stream_);
    }

    void dequant_fp8_to_bf16(const checkpoint::TensorInfo& tw, int rows, int cols,
                             std::span<const float> scales, weights::DenseFormat src_fmt,
                             std::string_view tag, void* wbf_ptr, cuda::DeviceBuffer& temp_raw) {
        const std::size_t expect_w = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
        SEPPIA_CHECK(tw.storage == weights::Storage::fp8_e4m3 && tw.bytes == expect_w,
                     "qwen35 load: fp8 LoRA base size mismatch for " + std::string(tag));
        const std::size_t w_aligned = math::align_up(expect_w, std::size_t{256});
        const std::size_t sc_bytes = scales.size() * sizeof(float);
        auto* raw_base = static_cast<std::byte*>(
            acquire_stage(lora_raw_stage_, w_aligned + sc_bytes, k_quant_stage_cap_bytes, temp_raw));
        const std::array<cuda::UploadSlice, 2> slices{{
            {tw.mapped, tw.file_offset, tw.bytes, raw_base, tw.mapped ? nullptr : tw.data},
            {nullptr, 0, sc_bytes, raw_base + w_aligned,
             reinterpret_cast<const std::byte*>(scales.data())},
        }};
        uploader_.upload(slices, stream_);
        const weights::Dense src{raw_base, raw_base + w_aligned, nullptr, nullptr, rows, cols, 0,
                                 src_fmt};
        kernels::dense::dequant_rows(src, wbf_ptr, stream_);
    }

    weights::Dense dense_lora(std::string_view name, int rows, int cols,
                              std::optional<weights::DenseFormat> force_fmt) {
        const std::string nm(name);
        SEPPIA_CHECK(rows > 0 && cols > 0 && (cols % 32) == 0,
                     "qwen35 load: LoRA target needs cols % 32 == 0: " + nm);
        const std::size_t elems = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
        const std::size_t wbf_bytes = elems * sizeof(uint16_t);
        cuda::DeviceBuffer temp_wbf;
        cuda::DeviceBuffer temp_raw;
        cuda::DeviceBuffer temp_fac;
        void* wbf_ptr = acquire_stage(lora_wbf_stage_, wbf_bytes, k_quant_stage_cap_bytes, temp_wbf);

        const std::string_view stem_sv = lora::strip_weight_suffix(name);
        if (!is_gguf_ && !bundle_.contains(name)) {
            const auto ct = model::detect_ct_nvfp4(bundle_, stem_sv);
            SEPPIA_CHECK(ct.has_value(), "qwen35 load: missing LoRA base tensor " + nm);
            dequant_nvfp4_to_bf16(ct->weight_packed, ct->weight_scale, ct->weight_global_scale,
                                  rows, cols, true, name, wbf_ptr, temp_raw);
        } else {
            const checkpoint::TensorInfo& t = bundle_.require(name);
            const std::string stem(stem_sv);
            if (!is_gguf_ && t.storage == weights::Storage::u8 &&
                bundle_.contains(stem + ".weight_scale") &&
                bundle_.contains(stem + ".weight_scale_2")) {
                dequant_nvfp4_to_bf16(nm, stem + ".weight_scale", stem + ".weight_scale_2", rows,
                                      cols, false, name, wbf_ptr, temp_raw);
            } else if (!is_gguf_ && t.storage == weights::Storage::fp8_e4m3 &&
                       bundle_.contains(stem + ".weight_scale_inv")) {
                const checkpoint::TensorInfo& ts = bundle_.require(stem + ".weight_scale_inv");
                const std::size_t expect_elems = static_cast<std::size_t>(math::ceil_div(rows, 128)) *
                                                 static_cast<std::size_t>(math::ceil_div(cols, 128));
                const std::size_t eb = float_storage_elem_bytes(ts.storage);
                SEPPIA_CHECK(eb > 0 && ts.bytes == expect_elems * eb,
                             "qwen35 load: fp8_block LoRA scale size mismatch for " + nm);
                const std::vector<float> vals = bundle_.read_f32(ts.name);
                SEPPIA_CHECK(vals.size() == expect_elems,
                             "qwen35 load: fp8_block LoRA scale numel mismatch for " + nm);
                dequant_fp8_to_bf16(t, rows, cols, vals, weights::DenseFormat::fp8_block, name,
                                    wbf_ptr, temp_raw);
            } else if (!is_gguf_ && t.storage == weights::Storage::fp8_e4m3 &&
                       bundle_.contains(stem + ".weight_scale")) {
                std::vector<float> row_scales;
                row_scales.reserve(static_cast<std::size_t>(rows));
                append_fp8_row_scales(stem + ".weight_scale", rows, name, row_scales);
                dequant_fp8_to_bf16(t, rows, cols, row_scales, weights::DenseFormat::fp8, name,
                                    wbf_ptr, temp_raw);
            } else if (is_float_storage(t.storage)) {
                if (t.storage == weights::Storage::bf16) {
                    SEPPIA_CHECK(t.bytes == wbf_bytes,
                                 "qwen35 load: bf16 LoRA base size mismatch for " + nm);
                    const cuda::UploadSlice sl{t.mapped, t.file_offset, t.bytes, wbf_ptr,
                                               t.mapped ? nullptr : t.data};
                    uploader_.upload(std::span<const cuda::UploadSlice>(&sl, 1), stream_);
                } else {
                    const std::vector<float> vals = bundle_.read_f32(name);
                    SEPPIA_CHECK(vals.size() == elems,
                                 "qwen35 load: float LoRA base numel mismatch for " + nm);
                    host_stage_.upload_bf16_to(wbf_ptr, vals, uploader_, stream_);
                    host_stage_.flush(uploader_, stream_);
                }
            } else {
                const auto fmt = model::storage_to_dense(t.storage);
                SEPPIA_CHECK(fmt.has_value(), "qwen35 load: unsupported LoRA base format for " + nm);
                const auto expect_b = weights::storage_bytes(
                    t.storage, static_cast<std::size_t>(cols), static_cast<std::size_t>(rows));
                SEPPIA_CHECK(expect_b.has_value() && t.bytes == *expect_b,
                             "qwen35 load: quantized LoRA base size mismatch for " + nm);
                const std::size_t raw_a = math::align_up(t.bytes, std::size_t{256});
                const std::size_t split_a =
                    (*fmt == weights::DenseFormat::q8_0)
                        ? math::align_up(elems + (elems / 32u) * sizeof(uint16_t), std::size_t{256})
                        : 0;
                auto* raw_base = static_cast<std::byte*>(
                    acquire_stage(lora_raw_stage_, raw_a + split_a, k_quant_stage_cap_bytes,
                                  temp_raw));
                const cuda::UploadSlice sl{t.mapped, t.file_offset, t.bytes, raw_base,
                                           t.mapped ? nullptr : t.data};
                uploader_.upload(std::span<const cuda::UploadSlice>(&sl, 1), stream_);
                weights::Dense src{raw_base, nullptr, nullptr, nullptr, rows, cols, 0, *fmt};
                if (*fmt == weights::DenseFormat::q8_0) {
                    const std::size_t n_blk = elems / 32u;
                    std::byte* qs = raw_base + raw_a;
                    kernels::dense::split_q8_0(raw_base, n_blk, qs, qs + elems, stream_);
                    src = weights::Dense{qs, qs + elems, nullptr, nullptr, rows, cols, 0,
                                         weights::DenseFormat::q8_0};
                }
                kernels::dense::dequant_rows(src, wbf_ptr, stream_);
            }
        }

        const std::size_t fac_bytes = lora::factor_bytes(*lora_stack_, lora::Apply::fold, name);
        void* fac_ptr = acquire_stage(lora_fac_stage_, fac_bytes, k_quant_stage_cap_bytes, temp_fac);
        const std::vector<lora::Factors> factors = lora::read_factors(
            *lora_stack_, lora::Apply::fold, name, fac_ptr, stream_, &uploader_);
        constexpr std::size_t k_fold_scratch_bytes = std::size_t{16} << 20;
        if (!lora_fold_scratch_) {
            lora_fold_scratch_ = cuda::DeviceBuffer(k_fold_scratch_bytes);
        }
        lora::fold_bf16(wbf_ptr, rows, cols, factors, stream_, lora_fold_scratch_.data(),
                        lora_fold_scratch_.bytes());

        weights::Dense out{};
        std::size_t out_bytes = 0;
        const weights::DenseFormat req = force_fmt.value_or(target_dense_);
        if (req == weights::DenseFormat::mxfp8 && rows >= 32 && (cols % 32) == 0) {
            out = quantize_bf16_to_mxfp8(wbf_ptr, rows, cols);
            const std::size_t swz_b =
                out.swizzled_scales ? kernels::dense::mxfp8_swizzled_scale_bytes(rows, cols) : 0u;
            out_bytes = elems + (elems / 32u) + swz_b;
        } else if (req == weights::DenseFormat::fp8 && rows >= 32 && (cols % 16) == 0) {
            void* q_dev = heap_.alloc(elems, 256);
            void* sc_dev = heap_.alloc(static_cast<std::size_t>(rows) * sizeof(float), 256);
            kernels::dense::quantize_fp8_rows(wbf_ptr, rows, cols, q_dev,
                                              static_cast<float*>(sc_dev), stream_);
            out = weights::Dense{q_dev, sc_dev, nullptr, nullptr, rows, cols, 0,
                                 weights::DenseFormat::fp8};
            out_bytes = elems + static_cast<std::size_t>(rows) * sizeof(float);
        } else if (req == weights::DenseFormat::int8 && rows >= 32 && (cols % 16) == 0) {
            void* q_dev = heap_.alloc(elems, 256);
            void* sc_dev = heap_.alloc(static_cast<std::size_t>(rows) * sizeof(float), 256);
            kernels::dense::quantize_int8_rows(wbf_ptr, rows, cols, q_dev,
                                               static_cast<float*>(sc_dev), stream_);
            out = weights::Dense{q_dev, sc_dev, nullptr, nullptr, rows, cols, 0,
                                 weights::DenseFormat::int8};
            out_bytes = elems + static_cast<std::size_t>(rows) * sizeof(float);
        } else {
            void* dst = heap_.alloc(wbf_bytes, 256);
            CUDA_CHECK(cudaMemcpyAsync(dst, wbf_ptr, wbf_bytes, cudaMemcpyDeviceToDevice, stream_));
            out = weights::Dense{dst, nullptr, nullptr, nullptr, rows, cols, 0,
                                 weights::DenseFormat::bf16};
            out_bytes = wbf_bytes;
        }
        if (temp_wbf || temp_raw || temp_fac) cuda::sync_setup(stream_);
        lora_applied_.insert(std::string(lora::strip_prefixes(name)));
        ++lora_tensors_;
        lora_bytes_ += out_bytes;
        return out;
    }

    std::optional<weights::Dense> upload_s8tc(
        std::span<const std::pair<const checkpoint::TensorInfo*, int>> parts, int total_rows,
        int cols, weights::DenseFormat fmt, std::size_t total_bytes) {
        const std::size_t packed_b = kernels::dense::s8tc_matrix_bytes(fmt, total_rows, cols);
        if (packed_b == 0) return std::nullopt;
        cuda::DeviceBuffer temp_raw;
        auto* raw_ptr = static_cast<std::byte*>(
            acquire_stage(s8tc_stage_, total_bytes, k_quant_stage_cap_bytes, temp_raw));
        std::vector<cuda::UploadSlice> slices;
        slices.reserve(parts.size());
        std::size_t off = 0;
        for (const auto& [tp, rp] : parts) {
            (void)rp;
            slices.push_back(cuda::UploadSlice{tp->mapped, tp->file_offset, tp->bytes,
                                               raw_ptr + off, tp->mapped ? nullptr : tp->data});
            off += tp->bytes;
        }
        uploader_.upload(slices, stream_);
        void* dst = heap_.alloc(packed_b, 256);
        kernels::dense::repack_to_s8tc(raw_ptr, fmt, total_rows, cols, dst, stream_);
        if (temp_raw) cuda::sync_setup(stream_);
        weights::Dense out{dst, nullptr, nullptr, nullptr, total_rows, cols, 0, fmt};
        out.layout = weights::DenseLayout::s8tc_16x32;
        return out;
    }

    std::optional<weights::Dense> upload_q8_split(
        std::span<const std::pair<const checkpoint::TensorInfo*, int>> parts, int total_rows,
        int cols, std::size_t total_bytes) {
        if ((cols % 32) != 0) return std::nullopt;
        const std::size_t elems = static_cast<std::size_t>(total_rows) * cols;
        const std::size_t n_blk = elems / 32u;
        if (total_bytes != n_blk * 34u) return std::nullopt;
        cuda::DeviceBuffer temp_raw;
        auto* raw_ptr = static_cast<std::byte*>(
            acquire_stage(s8tc_stage_, total_bytes, k_quant_stage_cap_bytes, temp_raw));
        std::vector<cuda::UploadSlice> slices;
        slices.reserve(parts.size());
        std::size_t off = 0;
        for (const auto& [tp, rp] : parts) {
            (void)rp;
            slices.push_back(cuda::UploadSlice{tp->mapped, tp->file_offset, tp->bytes,
                                               raw_ptr + off, tp->mapped ? nullptr : tp->data});
            off += tp->bytes;
        }
        uploader_.upload(slices, stream_);
        const std::size_t ds_b = n_blk * sizeof(uint16_t);
        auto* dst = static_cast<std::byte*>(heap_.alloc(elems + ds_b, 256));
        kernels::dense::split_q8_0(raw_ptr, n_blk, dst, dst + elems, stream_);
        if (temp_raw) cuda::sync_setup(stream_);
        return weights::Dense{dst, dst + elems, nullptr, nullptr, total_rows, cols, 0,
                              weights::DenseFormat::q8_0};
    }

    std::optional<weights::Dense> upload_fp8_repack(
        std::span<const std::pair<const checkpoint::TensorInfo*, int>> parts, int total_rows,
        int cols, weights::DenseFormat fmt, std::size_t total_bytes) {
        const std::size_t elems = static_cast<std::size_t>(total_rows) * cols;
        const std::size_t raw_a = math::align_up(total_bytes, std::size_t{256});
        const std::size_t split_a =
            (fmt == weights::DenseFormat::q8_0)
                ? math::align_up(elems + (elems / 32u) * sizeof(uint16_t), std::size_t{256})
                : 0;
        cuda::DeviceBuffer temp_raw;
        cuda::DeviceBuffer temp_bf16;
        auto* raw_base = static_cast<std::byte*>(
            acquire_stage(s8tc_stage_, raw_a + split_a, k_quant_stage_cap_bytes, temp_raw));
        void* bf16_ptr = acquire_stage(quant_stage_, elems * sizeof(uint16_t),
                                       k_quant_stage_cap_bytes, temp_bf16);
        std::vector<cuda::UploadSlice> slices;
        slices.reserve(parts.size());
        std::size_t off = 0;
        for (const auto& [tp, rp] : parts) {
            (void)rp;
            slices.push_back(cuda::UploadSlice{tp->mapped, tp->file_offset, tp->bytes,
                                               raw_base + off, tp->mapped ? nullptr : tp->data});
            off += tp->bytes;
        }
        uploader_.upload(slices, stream_);
        weights::Dense src{raw_base, nullptr, nullptr, nullptr, total_rows, cols, 0, fmt};
        if (fmt == weights::DenseFormat::q8_0) {
            const std::size_t n_blk = elems / 32u;
            std::byte* qs = raw_base + raw_a;
            kernels::dense::split_q8_0(raw_base, n_blk, qs, qs + elems, stream_);
            src = weights::Dense{qs, qs + elems, nullptr, nullptr, total_rows, cols, 0,
                                 weights::DenseFormat::q8_0};
        }
        kernels::dense::dequant_rows(src, bf16_ptr, stream_);
        void* q_dev = heap_.alloc(elems, 256);
        void* sc_dev = heap_.alloc(static_cast<std::size_t>(total_rows) * sizeof(float), 256);
        kernels::dense::quantize_fp8_rows(bf16_ptr, total_rows, cols, q_dev,
                                          static_cast<float*>(sc_dev), stream_);
        if (temp_raw || temp_bf16) cuda::sync_setup(stream_);
        return weights::Dense{q_dev, sc_dev, nullptr, nullptr, total_rows, cols, 0,
                              weights::DenseFormat::fp8};
    }

    template <class AllocPlaneFn, class QueueDstFn>
    weights::Expert load_fp8_block_per_expert(const std::string& pfx, int num_experts, int inter,
                                              int hidden, bool on_host, AllocPlaneFn&& alloc_plane,
                                              QueueDstFn&& queue_dst) {
        weights::Expert ex{};
        const Fp8BlockPlanes planes = measure_fp8_block_planes(num_experts, inter, hidden);
        SEPPIA_CHECK(planes.w13_total_bytes > 0,
                     "qwen35 load: fp8_block experts require inter and hidden % 128 == 0");
        std::byte* w13_dst = alloc_plane(planes.w13_total_bytes, pfx + "w13", ex.w13);
        std::byte* w13_sc_dst =
            alloc_plane(planes.w13_scale_total_bytes, pfx + "w13_scale", ex.w13_scale);
        std::byte* w2_dst = alloc_plane(planes.w2_total_bytes, pfx + "w2", ex.w2);
        std::byte* w2_sc_dst =
            alloc_plane(planes.w2_scale_total_bytes, pfx + "w2_scale", ex.w2_scale);

        const std::size_t gate_sc_elems = planes.gate_sc_bytes / sizeof(float);
        const std::size_t down_sc_elems = planes.down_sc_bytes / sizeof(float);
        const auto e_cnt = static_cast<std::size_t>(num_experts);
        bool all_sc_f32 = true;
        bool all_sc_bf16 = true;
        std::vector<const checkpoint::TensorInfo*> sg_list(e_cnt);
        std::vector<const checkpoint::TensorInfo*> su_list(e_cnt);
        std::vector<const checkpoint::TensorInfo*> sd_list(e_cnt);

        for (int e = 0; e < num_experts; ++e) {
            const std::string ep = pfx + std::to_string(e) + ".";
            const checkpoint::TensorInfo& tg = bundle_.require(ep + "gate_proj.weight");
            const checkpoint::TensorInfo& sg = bundle_.require(ep + "gate_proj.weight_scale_inv");
            const checkpoint::TensorInfo& tu = bundle_.require(ep + "up_proj.weight");
            const checkpoint::TensorInfo& su = bundle_.require(ep + "up_proj.weight_scale_inv");
            const checkpoint::TensorInfo& td = bundle_.require(ep + "down_proj.weight");
            const checkpoint::TensorInfo& sd = bundle_.require(ep + "down_proj.weight_scale_inv");
            SEPPIA_CHECK(tg.storage == weights::Storage::fp8_e4m3 &&
                             tg.bytes == planes.gate_w_bytes &&
                             tu.storage == weights::Storage::fp8_e4m3 &&
                             tu.bytes == planes.gate_w_bytes &&
                             td.storage == weights::Storage::fp8_e4m3 &&
                             td.bytes == planes.down_w_bytes,
                         "qwen35 load: unexpected fp8_block expert weight at " + ep);
            const std::size_t ebg = float_storage_elem_bytes(sg.storage);
            const std::size_t ebu = float_storage_elem_bytes(su.storage);
            const std::size_t ebd = float_storage_elem_bytes(sd.storage);
            SEPPIA_CHECK(ebg > 0 && sg.bytes == gate_sc_elems * ebg && ebu > 0 &&
                             su.bytes == gate_sc_elems * ebu && ebd > 0 &&
                             sd.bytes == down_sc_elems * ebd,
                         "qwen35 load: unexpected fp8_block expert scale at " + ep);
            if (sg.storage != weights::Storage::f32 || su.storage != weights::Storage::f32 ||
                sd.storage != weights::Storage::f32) {
                all_sc_f32 = false;
            }
            if (sg.storage != weights::Storage::bf16 || su.storage != weights::Storage::bf16 ||
                sd.storage != weights::Storage::bf16) {
                all_sc_bf16 = false;
            }
            const auto eu = static_cast<std::size_t>(e);
            sg_list[eu] = &sg;
            su_list[eu] = &su;
            sd_list[eu] = &sd;
            queue_dst(tg, w13_dst + (2u * eu) * planes.gate_w_bytes);
            queue_dst(tu, w13_dst + (2u * eu + 1u) * planes.gate_w_bytes);
            queue_dst(td, w2_dst + eu * planes.down_w_bytes);
        }

        if (all_sc_f32) {
            for (int e = 0; e < num_experts; ++e) {
                const auto eu = static_cast<std::size_t>(e);
                queue_dst(*sg_list[eu], w13_sc_dst + (2u * eu) * planes.gate_sc_bytes);
                queue_dst(*su_list[eu], w13_sc_dst + (2u * eu + 1u) * planes.gate_sc_bytes);
                queue_dst(*sd_list[eu], w2_sc_dst + eu * planes.down_sc_bytes);
            }
        } else {
            const std::size_t w13_elems = 2u * e_cnt * gate_sc_elems;
            const std::size_t w2_elems = e_cnt * down_sc_elems;
            std::vector<float> w13_f32;
            std::vector<float> w2_f32;
            float* w13_out = nullptr;
            float* w2_out = nullptr;
            if (on_host) {
                w13_out = reinterpret_cast<float*>(w13_sc_dst);
                w2_out = reinterpret_cast<float*>(w2_sc_dst);
            } else {
                w13_f32.resize(w13_elems);
                w2_f32.resize(w2_elems);
                w13_out = w13_f32.data();
                w2_out = w2_f32.data();
            }
            if (all_sc_bf16) {
                std::vector<uint16_t> w13_raw(w13_elems);
                std::vector<uint16_t> w2_raw(w2_elems);
                std::vector<cuda::HostReadSlice> reads;
                reads.reserve(e_cnt * 3u);
                for (std::size_t eu = 0; eu < e_cnt; ++eu) {
                    const auto push = [&](const checkpoint::TensorInfo& ti, uint16_t* dst) {
                        reads.push_back(cuda::HostReadSlice{ti.mapped, ti.file_offset, ti.bytes,
                                                            dst, ti.mapped ? nullptr : ti.data});
                    };
                    push(*sg_list[eu], w13_raw.data() + (2u * eu) * gate_sc_elems);
                    push(*su_list[eu], w13_raw.data() + (2u * eu + 1u) * gate_sc_elems);
                    push(*sd_list[eu], w2_raw.data() + eu * down_sc_elems);
                }
                uploader_.read_host_batch(reads);
                for (std::size_t i = 0; i < w13_elems; ++i) w13_out[i] = bf16_to_f32(w13_raw[i]);
                for (std::size_t i = 0; i < w2_elems; ++i) w2_out[i] = bf16_to_f32(w2_raw[i]);
            } else {
                for (std::size_t eu = 0; eu < e_cnt; ++eu) {
                    const std::vector<float> vg = bundle_.read_f32(sg_list[eu]->name);
                    const std::vector<float> vu = bundle_.read_f32(su_list[eu]->name);
                    const std::vector<float> vd = bundle_.read_f32(sd_list[eu]->name);
                    std::memcpy(w13_out + (2u * eu) * gate_sc_elems, vg.data(),
                                planes.gate_sc_bytes);
                    std::memcpy(w13_out + (2u * eu + 1u) * gate_sc_elems, vu.data(),
                                planes.gate_sc_bytes);
                    std::memcpy(w2_out + eu * down_sc_elems, vd.data(), planes.down_sc_bytes);
                }
            }
            if (!on_host) {
                const std::array<cuda::UploadSlice, 2> sc_slices{{
                    {nullptr, 0, planes.w13_scale_total_bytes, w13_sc_dst,
                     reinterpret_cast<const std::byte*>(w13_f32.data())},
                    {nullptr, 0, planes.w2_scale_total_bytes, w2_sc_dst,
                     reinterpret_cast<const std::byte*>(w2_f32.data())},
                }};
                uploader_.upload(sc_slices, stream_);
            }
        }
        ex.w13_format = weights::ExpertFormat::fp8_block;
        ex.w2_format = weights::ExpertFormat::fp8_block;
        ex.gate_up = weights::GateUpLayout::split;
        return ex;
    }

    template <class AllocPlaneFn, class QueueDstFn>
    weights::Expert load_bf16_per_expert(const std::string& pfx, int num_experts, int inter,
                                         int hidden, AllocPlaneFn&& alloc_plane,
                                         QueueDstFn&& queue_dst) {
        weights::Expert ex{};
        const std::size_t gate_b =
            static_cast<std::size_t>(inter) * static_cast<std::size_t>(hidden) * sizeof(uint16_t);
        const std::size_t e_cnt = static_cast<std::size_t>(num_experts);
        std::byte* w13_dst = alloc_plane(e_cnt * 2u * gate_b, pfx + "w13", ex.w13);
        std::byte* w2_dst = alloc_plane(e_cnt * gate_b, pfx + "w2", ex.w2);
        for (int e = 0; e < num_experts; ++e) {
            const std::string ep = pfx + std::to_string(e) + ".";
            const checkpoint::TensorInfo& tg = bundle_.require(ep + "gate_proj.weight");
            const checkpoint::TensorInfo& tu = bundle_.require(ep + "up_proj.weight");
            const checkpoint::TensorInfo& td = bundle_.require(ep + "down_proj.weight");
            SEPPIA_CHECK(tg.storage == weights::Storage::bf16 && tg.bytes == gate_b &&
                             tu.storage == weights::Storage::bf16 && tu.bytes == gate_b &&
                             td.storage == weights::Storage::bf16 && td.bytes == gate_b,
                         "qwen35 load: per-expert bf16 size mismatch at " + ep);
            const auto eu = static_cast<std::size_t>(e);
            queue_dst(tg, w13_dst + (2u * eu) * gate_b);
            queue_dst(tu, w13_dst + (2u * eu + 1u) * gate_b);
            queue_dst(td, w2_dst + eu * gate_b);
        }
        ex.w13_format = weights::ExpertFormat::bf16;
        ex.w2_format = weights::ExpertFormat::bf16;
        ex.gate_up = weights::GateUpLayout::split;
        return ex;
    }

    template <class AllocPlaneFn, class QueueDstFn>
    weights::Expert load_nvfp4_per_expert(const std::string& pfx, int num_experts, int inter,
                                          int hidden, bool on_host, AllocPlaneFn&& alloc_plane,
                                          QueueDstFn&& queue_dst, bool ct_nvfp4) {
        weights::Expert ex{};
        const model::Nvfp4ExpertPlanes planes =
            model::nvfp4_expert_planes(num_experts, inter, hidden);
        SEPPIA_CHECK(planes.w13_total_bytes > 0,
                     "qwen35 load: nvfp4 experts require inter and hidden % 16 == 0");
        std::byte* w13_dst = alloc_plane(planes.w13_total_bytes, pfx + "w13", ex.w13);
        std::byte* w13_sc_dst =
            alloc_plane(planes.w13_scale_total_bytes, pfx + "w13_scale", ex.w13_scale);
        std::byte* w2_dst = alloc_plane(planes.w2_total_bytes, pfx + "w2", ex.w2);
        std::byte* w2_sc_dst =
            alloc_plane(planes.w2_scale_total_bytes, pfx + "w2_scale", ex.w2_scale);

        const auto e_cnt = static_cast<std::size_t>(num_experts);
        std::vector<const checkpoint::TensorInfo*> tg_list(e_cnt);
        std::vector<const checkpoint::TensorInfo*> sg_list(e_cnt);
        std::vector<const checkpoint::TensorInfo*> tu_list(e_cnt);
        std::vector<const checkpoint::TensorInfo*> su_list(e_cnt);
        std::vector<const checkpoint::TensorInfo*> s2_list(e_cnt * 3u);

        const char* w_sfx = ct_nvfp4 ? ".weight_packed" : ".weight";
        const char* s2_sfx = ct_nvfp4 ? ".weight_global_scale" : ".weight_scale_2";
        bool all_s2_f32 = true;
        for (int e = 0; e < num_experts; ++e) {
            const std::string ep = pfx + std::to_string(e) + ".";
            const checkpoint::TensorInfo& tg = bundle_.require(ep + "gate_proj" + w_sfx);
            const checkpoint::TensorInfo& sg = bundle_.require(ep + "gate_proj.weight_scale");
            const checkpoint::TensorInfo& sg2 = bundle_.require(ep + "gate_proj" + s2_sfx);
            const checkpoint::TensorInfo& tu = bundle_.require(ep + "up_proj" + w_sfx);
            const checkpoint::TensorInfo& su = bundle_.require(ep + "up_proj.weight_scale");
            const checkpoint::TensorInfo& su2 = bundle_.require(ep + "up_proj" + s2_sfx);
            const checkpoint::TensorInfo& td = bundle_.require(ep + "down_proj" + w_sfx);
            const checkpoint::TensorInfo& sd = bundle_.require(ep + "down_proj.weight_scale");
            const checkpoint::TensorInfo& sd2 = bundle_.require(ep + "down_proj" + s2_sfx);
            SEPPIA_CHECK(tg.storage == weights::Storage::u8 && tg.bytes == planes.gate_w_bytes &&
                             tu.storage == weights::Storage::u8 &&
                             tu.bytes == planes.gate_w_bytes &&
                             td.storage == weights::Storage::u8 && td.bytes == planes.down_w_bytes,
                         "qwen35 load: unexpected nvfp4 expert weight at " + ep);
            SEPPIA_CHECK(sg.storage == weights::Storage::fp8_e4m3 &&
                             sg.bytes == planes.gate_sc_bytes &&
                             su.storage == weights::Storage::fp8_e4m3 &&
                             su.bytes == planes.gate_sc_bytes &&
                             sd.storage == weights::Storage::fp8_e4m3 &&
                             sd.bytes == planes.down_sc_bytes,
                         "qwen35 load: unexpected nvfp4 expert scale at " + ep);
            if (sg2.storage != weights::Storage::f32 || su2.storage != weights::Storage::f32 ||
                sd2.storage != weights::Storage::f32) {
                all_s2_f32 = false;
            }
            const auto eu = static_cast<std::size_t>(e);
            tg_list[eu] = &tg;
            sg_list[eu] = &sg;
            tu_list[eu] = &tu;
            su_list[eu] = &su;
            s2_list[eu] = &sg2;
            s2_list[e_cnt + eu] = &su2;
            s2_list[2u * e_cnt + eu] = &sd2;
            queue_dst(td, w2_dst + eu * planes.down_w_bytes);
            queue_dst(sd, w2_sc_dst + eu * planes.down_sc_bytes);
        }

        std::vector<float> s2_vals(e_cnt * 3u, 0.0f);
        if (all_s2_f32) {
            std::vector<cuda::HostReadSlice> s2_reads;
            s2_reads.reserve(s2_list.size());
            for (std::size_t i = 0; i < s2_list.size(); ++i) {
                const checkpoint::TensorInfo& ti = *s2_list[i];
                s2_reads.push_back(cuda::HostReadSlice{ti.mapped, ti.file_offset, sizeof(float),
                                                       &s2_vals[i], ti.mapped ? nullptr : ti.data});
            }
            uploader_.read_host_batch(s2_reads);
        } else {
            for (std::size_t i = 0; i < s2_list.size(); ++i) {
                const std::vector<float> v = bundle_.read_f32(s2_list[i]->name);
                SEPPIA_CHECK(v.size() == 1u, "qwen35 load: non-scalar nvfp4 global scale");
                s2_vals[i] = v[0];
            }
        }
        for (float& v : s2_vals) {
            if (ct_nvfp4) {
                SEPPIA_CHECK(std::isfinite(v) && v > 0.0f, "qwen35 load: invalid CT global scale");
                v = 1.0f / v;
            } else {
                SEPPIA_CHECK(std::isfinite(v) && v >= 0.0f, "qwen35 load: invalid weight_scale_2");
            }
        }

        const std::span<const float> gate_s2(s2_vals.data(), e_cnt);
        const std::span<const float> up_s2(s2_vals.data() + e_cnt, e_cnt);
        const std::span<const float> down_s2(s2_vals.data() + 2u * e_cnt, e_cnt);
        std::vector<float> w13_factors(e_cnt, 0.0f);

        const std::size_t per_exp_b = 2u * (planes.gate_w_bytes + planes.gate_sc_bytes);
        const int chunk_experts = std::max(
            1, std::min(num_experts,
                        static_cast<int>(k_nvfp4_chunk_bytes / std::max<std::size_t>(per_exp_b, 1u))));
        std::vector<cuda::HostReadSlice> gu_reads;
        gu_reads.reserve(static_cast<std::size_t>(chunk_experts) * 4u);

        for (int e0 = 0; e0 < num_experts; e0 += chunk_experts) {
            const int chunk_count = std::min(chunk_experts, num_experts - e0);
            const auto chunk_count_u = static_cast<std::size_t>(chunk_count);
            const std::size_t gw_chunk = chunk_count_u * planes.gate_w_bytes;
            const std::size_t gs_chunk = chunk_count_u * planes.gate_sc_bytes;
            nvfp4_raw_.resize(2u * (gw_chunk + gs_chunk));
            std::byte* g_raw = nvfp4_raw_.data();
            std::byte* gs_raw = g_raw + gw_chunk;
            std::byte* u_raw = gs_raw + gs_chunk;
            std::byte* us_raw = u_raw + gw_chunk;

            gu_reads.clear();
            auto push_read = [&](const checkpoint::TensorInfo& ti, std::byte* dst) {
                gu_reads.push_back(cuda::HostReadSlice{ti.mapped, ti.file_offset, ti.bytes, dst,
                                                       ti.mapped ? nullptr : ti.data});
            };
            for (int k = 0; k < chunk_count; ++k) {
                const auto ei = static_cast<std::size_t>(e0 + k);
                const auto ku = static_cast<std::size_t>(k);
                push_read(*tg_list[ei], g_raw + ku * planes.gate_w_bytes);
                push_read(*sg_list[ei], gs_raw + ku * planes.gate_sc_bytes);
                push_read(*tu_list[ei], u_raw + ku * planes.gate_w_bytes);
                push_read(*su_list[ei], us_raw + ku * planes.gate_sc_bytes);
            }
            uploader_.read_host_batch(gu_reads);

            const std::size_t e0_u = static_cast<std::size_t>(e0);
            const std::size_t out_w_off = e0_u * 2u * planes.gate_w_bytes;
            const std::size_t out_s_off = e0_u * 2u * planes.gate_sc_bytes;
            uint8_t* pack_codes = nullptr;
            uint8_t* pack_scales = nullptr;
            if (on_host) {
                pack_codes = reinterpret_cast<uint8_t*>(w13_dst + out_w_off);
                pack_scales = reinterpret_cast<uint8_t*>(w13_sc_dst + out_s_off);
            } else {
                nvfp4_codes_.resize(2u * gw_chunk);
                nvfp4_scales_.resize(2u * gs_chunk);
                pack_codes = nvfp4_codes_.data();
                pack_scales = nvfp4_scales_.data();
            }
            model::pack_modelopt_nvfp4_gate_up_batch(
                reinterpret_cast<const uint8_t*>(g_raw), reinterpret_cast<const uint8_t*>(gs_raw),
                gate_s2.subspan(e0_u, chunk_count_u), reinterpret_cast<const uint8_t*>(u_raw),
                reinterpret_cast<const uint8_t*>(us_raw), up_s2.subspan(e0_u, chunk_count_u),
                chunk_count, inter, hidden, pack_codes, pack_scales,
                std::span<float>(w13_factors.data() + e0_u, chunk_count_u));
            if (!on_host) {
                const std::array<cuda::UploadSlice, 2> up_slices{{
                    {nullptr, 0, 2u * gw_chunk, w13_dst + out_w_off,
                     reinterpret_cast<const std::byte*>(pack_codes)},
                    {nullptr, 0, 2u * gs_chunk, w13_sc_dst + out_s_off,
                     reinterpret_cast<const std::byte*>(pack_scales)},
                }};
                uploader_.upload(up_slices, stream_);
            }
        }

        ex.w13_factor = upload_f32(w13_factors);
        ex.w2_factor = upload_f32(down_s2);
        ex.w13_format = weights::ExpertFormat::nvfp4;
        ex.w2_format = weights::ExpertFormat::nvfp4;
        ex.gate_up = weights::GateUpLayout::interleaved;
        return ex;
    }

    const checkpoint::Bundle& bundle_;
    cuda::Uploader& uploader_;
    cuda::Heap& heap_;
    Stream stream_ = nullptr;
    weights::DenseFormat target_dense_ = weights::DenseFormat::bf16;
    bool dense_fp8_repack_ = false;
    bool is_gguf_ = false;
    std::string hf_prefix_;
    const lora::Stack* lora_stack_ = nullptr;
    model::HostStage host_stage_;
    std::vector<cuda::UploadSlice> pending_slices_;
    std::vector<cuda::HostReadSlice> pending_host_;
    cuda::DeviceBuffer quant_stage_;
    cuda::DeviceBuffer s8tc_stage_;
    cuda::DeviceBuffer lora_wbf_stage_;
    cuda::DeviceBuffer lora_raw_stage_;
    cuda::DeviceBuffer lora_fac_stage_;
    cuda::DeviceBuffer lora_fold_scratch_;
    std::unordered_set<std::string> lora_applied_;
    int lora_tensors_ = 0;
    std::size_t lora_bytes_ = 0;
    std::vector<std::byte> nvfp4_raw_;
    std::vector<uint8_t> nvfp4_codes_;
    std::vector<uint8_t> nvfp4_scales_;
};

weights::DenseFormat resolve_dense_format(const RuntimeConfig& cfg) {
    weights::DenseFormat fmt = cfg.profile.precision.dense;
    if (fmt == weights::DenseFormat::mxfp8 && !cfg.facts.has_block_scaled_mma) {
        perf::state().note_engine("dense_mxfp8_fallback",
                                  "qwen35: dense=mxfp8 requires sm_120a; fell back");
        fmt = cfg.facts.has_fp8 ? weights::DenseFormat::fp8 : weights::DenseFormat::int8;
    }
    if (fmt == weights::DenseFormat::fp8 && !cfg.facts.has_fp8) {
        fmt = weights::DenseFormat::int8;
    }
    return fmt;
}

constexpr std::size_t k_vmm_plane_min_bytes = std::size_t{2} << 20;

std::size_t cache_layer(Weights& w, LayerWeights& lw, int experts, int lru_slots,
                        int fetch_scratch_slots, Stream stream) {
    namespace cache = kernels::moe::cache;
    weights::Expert& ex = lw.moe.experts;
    const auto e = static_cast<std::size_t>(experts);
    const std::array<const void*, cache::k_max_planes> src{
        ex.w13, ex.w13_scale, ex.w13_factor, ex.w2, ex.w2_scale, ex.w2_factor};
    const std::array<std::size_t, cache::k_max_planes> total{
        pinned_bytes(w.moe_pinned, ex.w13),
        pinned_bytes(w.moe_pinned, ex.w13_scale),
        ex.w13_factor != nullptr ? e * sizeof(float) : 0,
        pinned_bytes(w.moe_pinned, ex.w2),
        pinned_bytes(w.moe_pinned, ex.w2_scale),
        ex.w2_factor != nullptr ? e * sizeof(float) : 0,
    };
    for (std::size_t i = 0; i < src.size(); ++i) {
        if (src[i] != nullptr && (total[i] == 0 || total[i] % e != 0)) return 0;
    }
    const int total_slots = fetch_scratch_slots + lru_slots;
    if (total_slots <= 0) return 0;
    std::size_t vram = cache::bytes(experts, lru_slots, fetch_scratch_slots);
    cache::Table t = cache::bind(w.heap.alloc(vram, 256), experts, lru_slots, fetch_scratch_slots);
    std::array<void*, cache::k_max_planes> dst{};
    for (std::size_t i = 0; i < src.size(); ++i) {
        if (src[i] == nullptr) continue;
        const std::size_t stride = total[i] / e;
        const std::size_t pool = static_cast<std::size_t>(total_slots) * stride;
        if (cuda::vmm_supported() && pool >= k_vmm_plane_min_bytes) {
            MoeCachePlane mp{};
            mp.stride_bytes = stride;
            mp.fetch_scratch_slots = fetch_scratch_slots;
            mp.heap.reserve(pool);
            const std::size_t gran = mp.heap.granularity_bytes();
            mp.chunk_bytes = gran;
            mp.heap.grow(pool, gran);
            dst[i] = mp.heap.base();
            vram += mp.heap.mapped_bytes();
            w.moe_cache_planes.push_back(std::move(mp));
        } else {
            dst[i] = w.heap.alloc(pool, 256);
            vram += pool;
        }
        t.planes[static_cast<std::size_t>(t.plane_count++)] = cache::Plane{
            static_cast<const std::byte*>(src[i]), static_cast<std::byte*>(dst[i]), stride};
    }
    ex.w13 = dst[0] != nullptr ? dst[0] : ex.w13;
    ex.w13_scale = dst[1] != nullptr ? dst[1] : ex.w13_scale;
    ex.w13_factor = dst[2] != nullptr ? static_cast<const float*>(dst[2]) : ex.w13_factor;
    ex.w2 = dst[3] != nullptr ? dst[3] : ex.w2;
    ex.w2_scale = dst[4] != nullptr ? dst[4] : ex.w2_scale;
    ex.w2_factor = dst[5] != nullptr ? static_cast<const float*>(dst[5]) : ex.w2_factor;
    cache::seed(t, stream);
    lw.moe.cache = t;
    return vram;
}

void init_moe_caches(Weights& w, const RuntimeConfig& cfg, const ModelConfig& model,
                     Stream stream) {
    if (w.moe_host_layers <= 0) return;
    const int experts = model.experts;
    if (cfg.memory_plan.resolved_spill_mode == SpillMode::hybrid &&
        cfg.memory_plan.has_spilled_experts) {
        SpillMoeConfig scfg{};
        scfg.device_id =
            cfg.memory_plan.cards.empty() ? 0 : cfg.memory_plan.cards[0].device_id;
        scfg.max_decode_rows = k_spill_max_decode_rows;
        scfg.is_wddm = os::k_is_windows;
        scfg.use_l2_prefetch = true;
        scfg.use_vmm = cfg.kv_grow;
        std::vector<std::size_t> spill_layer_indices;
        int total_spilled_layers = 0;
        const auto e_cnt = static_cast<std::size_t>(experts);
        for (std::size_t il = 0; il < w.layers.size(); ++il) {
            LayerWeights& lw = w.layers[il];
            const gpu::LayerExpertPlan lp = layer_expert_plan_for(cfg.memory_plan, lw.idx, experts);
            if (!is_layer_spilled(lp, experts)) continue;
            ++total_spilled_layers;
            if (lp.primary_vram_slots <= 0) continue;
            const weights::Expert& ex = lw.moe.experts;
            if (ex.w13_format != weights::ExpertFormat::mxfp4 ||
                ex.w2_format != weights::ExpertFormat::mxfp4 ||
                ex.w13_layout != weights::ExpertLayout::row_major ||
                ex.w2_layout != weights::ExpertLayout::row_major) {
                continue;
            }
            const std::size_t w13_tot = pinned_bytes(w.moe_pinned, ex.w13);
            const std::size_t w2_tot = pinned_bytes(w.moe_pinned, ex.w2);
            if (w13_tot == 0 || w2_tot == 0 || (w13_tot % e_cnt) != 0 || (w2_tot % e_cnt) != 0) {
                continue;
            }
            SpillMoeLayerDesc desc{};
            desc.layer = lw.idx;
            desc.vram_slots = lp.primary_vram_slots;
            desc.slot_weight = 1.0f;
            desc.w13_stride_bytes = w13_tot / e_cnt;
            desc.w2_stride_bytes = w2_tot / e_cnt;
            desc.host_experts = ex;
            desc.shape = nn::moe_shape(model, false);
            scfg.layers.push_back(desc);
            spill_layer_indices.push_back(il);
        }
        if (!scfg.layers.empty() &&
            static_cast<int>(scfg.layers.size()) == total_spilled_layers) {
            w.spill_moe = SpillMoe::create(scfg, cfg.facts, stream);
            for (std::size_t si = 0; si < spill_layer_indices.size(); ++si) {
                LayerWeights& lw = w.layers[spill_layer_indices[si]];
                lw.moe.experts = w.spill_moe->layer_gpu_view(static_cast<int>(si));
                lw.moe.spill_index = static_cast<int>(si);
            }
            char msg[224];
            std::snprintf(msg, sizeof(msg),
                          "qwen35: spill-moe hybrid active (%zu layers, m_cross=%d, %.2f GiB pinned host)",
                          spill_layer_indices.size(), w.spill_moe->crossover_tokens(),
                          static_cast<double>(cuda::PinnedHost::total_pinned_bytes()) /
                              (k_mib_bytes * 1024.0));
            log::info(msg);
            return;
        }
    }
    int cached = 0;
    int min_lru_slots = 0;
    bool has_fetch_scratch = false;
    w.moe_cache_planes.reserve(w.layers.size() * 2u);
    for (LayerWeights& lw : w.layers) {
        const gpu::LayerExpertPlan lp = layer_expert_plan_for(cfg.memory_plan, lw.idx, experts);
        if (!is_layer_host_backed(lp, experts)) continue;
        if (lp.primary_vram_slots <= 0 && lp.fetch_scratch_slots <= 0) continue;
        const std::size_t b =
            cache_layer(w, lw, experts, lp.primary_vram_slots, lp.fetch_scratch_slots, stream);
        if (b == 0) {
            perf::state().note("moe_cache", "qwen35: unsupported expert layout stays zero-copy");
            continue;
        }
        min_lru_slots =
            (cached == 0) ? lp.primary_vram_slots : std::min(min_lru_slots, lp.primary_vram_slots);
        if (lp.fetch_scratch_slots > 0) has_fetch_scratch = true;
        ++cached;
    }
    cuda::sync_setup(stream);
    if (cached == 0) return;
    const int decode_m = cfg.enable_spec ? 8 : 1;
    const int min_live_floor =
        std::min(std::max(1, experts - 1), std::max(1, decode_m * std::max(1, k_top_k)));
    w.moe_cache_max_slots = min_lru_slots;
    w.moe_cache_live_slots = min_lru_slots;
    w.moe_cache_floor_slots = has_fetch_scratch ? 0 : std::min(min_lru_slots, min_live_floor);
}

}  // namespace

std::unique_ptr<Weights> load_weights(const RuntimeConfig& cfg, const ModelConfig& model,
                                      Stream stream) {
    checkpoint::Bundle bundle(cfg.model_path, cfg.extra_weights);
    if (cfg.verify_pack && !bundle.verify_all_packs()) {
        throw std::runtime_error("qwen35 load: Pack v3 SHA-256 verification failed");
    }
    const std::vector<std::array<uint8_t, 32>> pack_ids = bundle.pack_ids();
    cuda::Uploader uploader;

    auto w = std::make_unique<Weights>();
    const weights::DenseFormat dense_fmt = resolve_dense_format(cfg);
    const bool dense_fp8_repack = cfg.policy.dense_fp8_repack && cfg.facts.has_fp8;
    const bool is_gguf = bundle.container() == weights::Container::gguf;
    const std::string hf_pfx = is_gguf ? std::string{} : detect_hf_prefix(bundle);

    const std::string embed_name = is_gguf ? "token_embd.weight" : (hf_pfx + "embed_tokens.weight");
    const std::string head_name =
        is_gguf ? (bundle.contains("output.weight") ? "output.weight" : "token_embd.weight")
                : (bundle.contains("lm_head.weight")
                       ? "lm_head.weight"
                       : (bundle.contains(hf_pfx + "lm_head.weight")
                              ? (hf_pfx + "lm_head.weight")
                              : embed_name));
    const std::string final_norm_name = is_gguf ? "output_norm.weight" : (hf_pfx + "norm.weight");

    const int hidden = model.hidden;
    const int vocab = model.vocab_size;
    const int full_iv = effective_full_interval(model);
    const int q_heads = model.q_heads;
    const int kv_heads = model.kv_heads;
    const int head_dim = model.head_dim;
    const int gdn_k_heads = model.gdn_k_heads > 0 ? model.gdn_k_heads : k_gdn_k_heads;
    const int gdn_v_heads = model.gdn_v_heads > 0 ? model.gdn_v_heads : k_gdn_v_heads;
    const int gdn_hd = model.gdn_head_dim > 0 ? model.gdn_head_dim : k_gdn_head_dim;
    const int gdn_conv_k = model.gdn_conv_k > 0 ? model.gdn_conv_k : k_gdn_conv_k;
    const int gdn_qkv_dim = (2 * gdn_k_heads + gdn_v_heads) * gdn_hd;
    const int gdn_val_dim = gdn_v_heads * gdn_hd;
    const int experts = model.experts;
    const int moe_inter = model.inter_size;
    const int sh_inter = model.shared_inter_size > 0 ? model.shared_inter_size : k_shared_inter;

    std::unique_ptr<lora::Stack> lora_stack;
    if (!cfg.loras.empty()) {
        LoraAliasCtx alias_ctx{
            .bundle = &bundle,
            .is_gguf = is_gguf,
            .hf_prefix = hf_pfx,
            .embed_name = embed_name,
            .head_name = head_name,
            .num_layers = model.num_layers,
            .full_iv = full_iv,
            .q_rows = q_heads * head_dim * 2,
            .kv_rows = kv_heads * head_dim,
            .gdn_qkv_dim = gdn_qkv_dim,
            .gdn_v_heads = gdn_v_heads,
        };
        std::vector<lora::File> lfiles;
        lfiles.reserve(cfg.loras.size());
        for (const auto& [path, scale] : cfg.loras) {
            lfiles.push_back(lora::File{path, scale, lora::Apply::fold});
        }
        const std::vector<lora::Linear> linears =
            collect_dense_linears(alias_ctx, model, cfg.policy.is_embed_host);
        lora::KeyPolicy policy{};
        policy.ctx = &alias_ctx;
        policy.alias = &resolve_lora_alias;
        if (const gguf::File* gf = bundle.gguf()) {
            if (const auto arch = gf->kv_string("general.architecture")) {
                policy.expected_arch = std::string(*arch);
            }
        }
        lora_stack = std::make_unique<lora::Stack>(lora::open(lfiles, linears, std::move(policy)));
    }

    WeightLoader ld(bundle, uploader, w->heap, stream, dense_fmt, dense_fp8_repack,
                    lora_stack.get());

    const checkpoint::TensorInfo& emb_ti = bundle.require(embed_name);
    if (cfg.policy.is_embed_host) {
        const std::size_t emb_bytes =
            static_cast<std::size_t>(vocab) * static_cast<std::size_t>(hidden) * sizeof(uint16_t);
        auto copy_embed_host = [&](void* dst) {
            if (emb_ti.storage == weights::Storage::bf16) {
                SEPPIA_CHECK(emb_ti.bytes == emb_bytes, "qwen35 load: host embed bf16 size mismatch");
                ld.queue_host_slice(emb_ti, dst);
            } else {
                const std::vector<float> vals = bundle.read_f32(embed_name);
                SEPPIA_CHECK(vals.size() == static_cast<std::size_t>(vocab) * hidden,
                             "qwen35 load: host embed numel mismatch");
                auto* bf = static_cast<uint16_t*>(dst);
                for (std::size_t i = 0; i < vals.size(); ++i) bf[i] = f32_to_bf16(vals[i]);
            }
        };
        const std::size_t headroom_bytes = os::host_pin_headroom_bytes();
        bool embed_uva_ok = false;
        if (os::has_ram_headroom(emb_bytes, headroom_bytes)) {
            if (auto mapped = cuda::try_map(emb_bytes, headroom_bytes)) {
                copy_embed_host(mapped->data());
                w->embed = weights::Dense{mapped->device_ptr(), nullptr, nullptr, nullptr, vocab,
                                          hidden, 0, weights::DenseFormat::bf16};
                w->embed_mapped = std::move(*mapped);
                w->embed_on_host = false;
                embed_uva_ok = true;
            } else if (auto pinned = cuda::try_pin(emb_bytes, headroom_bytes)) {
                if (void* dev_ptr = pinned->device_ptr(); dev_ptr != nullptr) {
                    copy_embed_host(pinned->data());
                    w->embed = weights::Dense{dev_ptr, nullptr, nullptr, nullptr, vocab, hidden, 0,
                                              weights::DenseFormat::bf16};
                    w->embed_pinned = std::move(*pinned);
                    w->embed_on_host = false;
                    embed_uva_ok = true;
                }
            }
        }
        if (!embed_uva_ok) {
            perf::state().note("embed_host_unmapped",
                               "qwen35 load: embedding table fell back from UVA to host staging");
            w->embed_on_host = true;
            auto pinned = os::has_ram_headroom(emb_bytes, headroom_bytes)
                              ? cuda::try_pin(emb_bytes, headroom_bytes)
                              : std::nullopt;
            std::byte* host_dst = nullptr;
            if (pinned) {
                w->embed_pinned = std::move(*pinned);
                host_dst = w->embed_pinned.data();
            } else {
                perf::state().note("embed_pageable",
                                   "qwen35: host embed fell back to pageable RAM");
                w->embed_host_fallback.resize(emb_bytes);
                host_dst = w->embed_host_fallback.data();
            }
            copy_embed_host(host_dst);
            w->embed = weights::Dense{host_dst, nullptr, nullptr, nullptr, vocab, hidden, 0,
                                      weights::DenseFormat::bf16};
        }
    } else {
        w->embed = ld.dense(embed_name, vocab, hidden, weights::DenseFormat::bf16, false, false);
    }

    w->final_norm = ld.norm_f32(final_norm_name, static_cast<std::size_t>(hidden), true);

    const bool allow_head_s8tc =
        is_gguf && bundle.contains(head_name) &&
        bundle.require(head_name).storage == weights::Storage::q6_k;
    weights::DenseFormat head_fmt =
        (cfg.policy.head == weights::DenseFormat::mxfp8) ? weights::DenseFormat::fp8 : cfg.policy.head;
    if (head_fmt == weights::DenseFormat::fp8 && !cfg.facts.has_fp8) {
        head_fmt = weights::DenseFormat::int8;
    }
    w->lm_head = ld.dense(head_name, vocab, hidden, head_fmt, allow_head_s8tc, false);

    w->layers.resize(static_cast<std::size_t>(model.num_layers));
    w->resolved_policy.wproj.resize(static_cast<std::size_t>(model.num_layers), dense_fmt);
    w->resolved_policy.wo.resize(static_cast<std::size_t>(model.num_layers), dense_fmt);
    w->resolved_policy.w13_expert.resize(static_cast<std::size_t>(model.num_layers),
                                         weights::ExpertFormat::bf16);
    w->resolved_policy.w2_expert.resize(static_cast<std::size_t>(model.num_layers),
                                        weights::ExpertFormat::bf16);
    w->resolved_policy.head = w->lm_head.format;
    w->resolved_policy.embed = w->embed.format;
    w->resolved_policy.is_embed_host = cfg.policy.is_embed_host;
    w->resolved_policy.dense_fp8_repack = dense_fp8_repack;

    int host_backed_layers = 0;
    for (int il = 0; il < model.num_layers; ++il) {
        if (is_layer_host_backed(layer_expert_plan_for(cfg.memory_plan, il, experts), experts)) {
            ++host_backed_layers;
        }
    }
    w->moe_host_layers = host_backed_layers;
    if (host_backed_layers > 0) {
        w->moe_pinned.reserve(static_cast<std::size_t>(host_backed_layers) * 6u);
    }

    struct RepackJob {
        int layer = 0;
        const void* w13_host = nullptr;
        const void* w2_host = nullptr;
        bool on_host = false;
    };
    std::vector<RepackJob> repack_jobs;

    log::progress("load", "done=0 total=" + std::to_string(model.num_layers) + " label=weights");
    for (int il = 0; il < model.num_layers; ++il) {
        LayerWeights& lw = w->layers[static_cast<std::size_t>(il)];
        lw.idx = il;
        lw.full_attn = is_full_layer(il, full_iv);

        const std::string gp = "blk." + std::to_string(il) + ".";
        const std::string hp = hf_pfx + "layers." + std::to_string(il) + ".";

        if (is_gguf) {
            lw.input_norm = ld.norm_f32(gp + "attn_norm.weight", static_cast<std::size_t>(hidden),
                                        false);
            const std::string pnorm = bundle.contains(gp + "post_attention_norm.weight")
                                          ? (gp + "post_attention_norm.weight")
                                          : (gp + "ffn_norm.weight");
            lw.post_norm = ld.norm_f32(pnorm, static_cast<std::size_t>(hidden), false);
        } else {
            lw.input_norm = ld.norm_f32(hp + "input_layernorm.weight",
                                        static_cast<std::size_t>(hidden), true);
            lw.post_norm = ld.norm_f32(hp + "post_attention_layernorm.weight",
                                       static_cast<std::size_t>(hidden), true);
        }

        if (lw.full_attn) {
            const int q_rows = q_heads * head_dim * 2;
            const int kv_rows = kv_heads * head_dim;
            if (is_gguf) {
                if (bundle.contains(gp + "attn_qkv.weight")) {
                    lw.attn.qkv = ld.dense(gp + "attn_qkv.weight", q_rows + 2 * kv_rows, hidden);
                } else {
                    lw.attn.qkv = ld.dense_stacked({{gp + "attn_q.weight", q_rows},
                                                    {gp + "attn_k.weight", kv_rows},
                                                    {gp + "attn_v.weight", kv_rows}},
                                                   hidden);
                    if (lw.attn.qkv.data == nullptr) {
                        lw.attn.q = ld.dense(gp + "attn_q.weight", q_rows, hidden);
                        lw.attn.k = ld.dense(gp + "attn_k.weight", kv_rows, hidden);
                        lw.attn.v = ld.dense(gp + "attn_v.weight", kv_rows, hidden);
                    }
                }
                lw.attn.o = ld.dense(gp + "attn_output.weight", hidden, q_heads * head_dim);
                lw.attn.q_norm =
                    ld.norm_f32(gp + "attn_q_norm.weight", static_cast<std::size_t>(head_dim), false);
                lw.attn.k_norm =
                    ld.norm_f32(gp + "attn_k_norm.weight", static_cast<std::size_t>(head_dim), false);
            } else {
                const std::string ap = hp + "self_attn.";
                if (ld.can_stack_float({{ap + "q_proj.weight", q_rows},
                                        {ap + "k_proj.weight", kv_rows},
                                        {ap + "v_proj.weight", kv_rows}})) {
                    lw.attn.qkv = ld.load_stacked_float({{ap + "q_proj.weight", q_rows},
                                                         {ap + "k_proj.weight", kv_rows},
                                                         {ap + "v_proj.weight", kv_rows}},
                                                        hidden);
                } else if (ld.can_stack_fp8_block({{ap + "q_proj.weight", q_rows},
                                                   {ap + "k_proj.weight", kv_rows},
                                                   {ap + "v_proj.weight", kv_rows}},
                                                  hidden)) {
                    lw.attn.qkv = ld.load_stacked_fp8_block({{ap + "q_proj.weight", q_rows},
                                                             {ap + "k_proj.weight", kv_rows},
                                                             {ap + "v_proj.weight", kv_rows}},
                                                            hidden);
                } else if (ld.can_stack_fp8({{ap + "q_proj.weight", q_rows},
                                             {ap + "k_proj.weight", kv_rows},
                                             {ap + "v_proj.weight", kv_rows}},
                                            hidden)) {
                    lw.attn.qkv = ld.load_stacked_fp8({{ap + "q_proj.weight", q_rows},
                                                       {ap + "k_proj.weight", kv_rows},
                                                       {ap + "v_proj.weight", kv_rows}},
                                                      hidden);
                } else {
                    lw.attn.q = ld.dense(ap + "q_proj.weight", q_rows, hidden);
                    lw.attn.k = ld.dense(ap + "k_proj.weight", kv_rows, hidden);
                    lw.attn.v = ld.dense(ap + "v_proj.weight", kv_rows, hidden);
                }
                lw.attn.o = ld.dense(ap + "o_proj.weight", hidden, q_heads * head_dim);
                lw.attn.q_norm =
                    ld.norm_f32(ap + "q_norm.weight", static_cast<std::size_t>(head_dim), true);
                lw.attn.k_norm =
                    ld.norm_f32(ap + "k_norm.weight", static_cast<std::size_t>(head_dim), true);
            }
            w->resolved_policy.wproj[static_cast<std::size_t>(il)] =
                lw.attn.qkv.data ? lw.attn.qkv.format : lw.attn.q.format;
            w->resolved_policy.wo[static_cast<std::size_t>(il)] = lw.attn.o.format;
        } else {
            if (is_gguf) {
                const bool has_qkv_gate = bundle.contains(gp + "attn_qkv_gate.weight");
                const bool has_ba = bundle.contains(gp + "ssm_beta_alpha.weight");
                const bool ba_aligned =
                    ((gdn_qkv_dim + gdn_val_dim) % 16) == 0 && ((2 * gdn_v_heads) % 16) == 0;
                if (has_qkv_gate && has_ba && ba_aligned) {
                    lw.gdn.qkv_z =
                        ld.dense_stacked({{gp + "attn_qkv_gate.weight", gdn_qkv_dim + gdn_val_dim},
                                          {gp + "ssm_beta_alpha.weight", 2 * gdn_v_heads}},
                                         hidden, false);
                    if (lw.gdn.qkv_z.data != nullptr) {
                        lw.gdn.qkv_z_has_ba = true;
                    }
                }
                if (!lw.gdn.qkv_z_has_ba) {
                    if (has_qkv_gate) {
                        lw.gdn.qkv_z =
                            ld.dense(gp + "attn_qkv_gate.weight", gdn_qkv_dim + gdn_val_dim, hidden);
                    } else {
                        lw.gdn.qkv = ld.dense(gp + "attn_qkv.weight", gdn_qkv_dim, hidden);
                        lw.gdn.z = ld.dense(gp + "attn_gate.weight", gdn_val_dim, hidden);
                    }
                    if (has_ba) {
                        lw.gdn.ba = ld.dense(gp + "ssm_beta_alpha.weight", 2 * gdn_v_heads, hidden,
                                             weights::DenseFormat::bf16);
                    } else {
                        lw.gdn.b = ld.dense(gp + "ssm_beta.weight", gdn_v_heads, hidden,
                                            weights::DenseFormat::bf16);
                        lw.gdn.a = ld.dense(gp + "ssm_alpha.weight", gdn_v_heads, hidden,
                                            weights::DenseFormat::bf16);
                    }
                }
                lw.gdn.conv_w =
                    ld.norm_f32(gp + "ssm_conv1d.weight",
                                static_cast<std::size_t>(gdn_qkv_dim) * gdn_conv_k, false);
                lw.gdn.a_log = ld.norm_f32(gp + "ssm_a", static_cast<std::size_t>(gdn_v_heads),
                                           false);
                lw.gdn.dt_bias = ld.norm_f32(gp + "ssm_dt.bias",
                                             static_cast<std::size_t>(gdn_v_heads), false);
                lw.gdn.norm_w = ld.norm_f32(gp + "ssm_norm.weight",
                                            static_cast<std::size_t>(gdn_hd), false);
                lw.gdn.out = ld.dense(gp + "ssm_out.weight", hidden, gdn_val_dim);
                lw.gdn.a_is_neg_exp = true;
                lw.gdn.head_map = kernels::gdn::HeadMap::tiled;
            } else {
                const std::string lp = hp + "linear_attn.";
                if (ld.can_stack_float({{lp + "in_proj_qkv.weight", gdn_qkv_dim},
                                        {lp + "in_proj_z.weight", gdn_val_dim},
                                        {lp + "in_proj_b.weight", gdn_v_heads},
                                        {lp + "in_proj_a.weight", gdn_v_heads}})) {
                    lw.gdn.qkv_z = ld.load_stacked_float({{lp + "in_proj_qkv.weight", gdn_qkv_dim},
                                                          {lp + "in_proj_z.weight", gdn_val_dim},
                                                          {lp + "in_proj_b.weight", gdn_v_heads},
                                                          {lp + "in_proj_a.weight", gdn_v_heads}},
                                                         hidden);
                    lw.gdn.qkv_z_has_ba = true;
                } else if (ld.can_stack_float({{lp + "in_proj_qkv.weight", gdn_qkv_dim},
                                               {lp + "in_proj_z.weight", gdn_val_dim}})) {
                    lw.gdn.qkv_z = ld.load_stacked_float({{lp + "in_proj_qkv.weight", gdn_qkv_dim},
                                                          {lp + "in_proj_z.weight", gdn_val_dim}},
                                                         hidden);
                } else if (ld.can_stack_fp8_block({{lp + "in_proj_qkv.weight", gdn_qkv_dim},
                                                   {lp + "in_proj_z.weight", gdn_val_dim}},
                                                  hidden)) {
                    lw.gdn.qkv_z = ld.load_stacked_fp8_block(
                        {{lp + "in_proj_qkv.weight", gdn_qkv_dim},
                         {lp + "in_proj_z.weight", gdn_val_dim}},
                        hidden);
                } else if (ld.can_stack_fp8({{lp + "in_proj_qkv.weight", gdn_qkv_dim},
                                             {lp + "in_proj_z.weight", gdn_val_dim}},
                                            hidden)) {
                    lw.gdn.qkv_z = ld.load_stacked_fp8({{lp + "in_proj_qkv.weight", gdn_qkv_dim},
                                                        {lp + "in_proj_z.weight", gdn_val_dim}},
                                                       hidden);
                } else {
                    lw.gdn.qkv = ld.dense(lp + "in_proj_qkv.weight", gdn_qkv_dim, hidden);
                    lw.gdn.z = ld.dense(lp + "in_proj_z.weight", gdn_val_dim, hidden);
                }
                if (!lw.gdn.qkv_z_has_ba) {
                    if (ld.can_stack_float({{lp + "in_proj_b.weight", gdn_v_heads},
                                            {lp + "in_proj_a.weight", gdn_v_heads}})) {
                        lw.gdn.ba = ld.load_stacked_float({{lp + "in_proj_b.weight", gdn_v_heads},
                                                           {lp + "in_proj_a.weight", gdn_v_heads}},
                                                          hidden, weights::DenseFormat::bf16);
                    } else {
                        lw.gdn.b = ld.dense(lp + "in_proj_b.weight", gdn_v_heads, hidden,
                                            weights::DenseFormat::bf16);
                        lw.gdn.a = ld.dense(lp + "in_proj_a.weight", gdn_v_heads, hidden,
                                            weights::DenseFormat::bf16);
                    }
                }
                lw.gdn.conv_w =
                    ld.norm_f32(lp + "conv1d.weight",
                                static_cast<std::size_t>(gdn_qkv_dim) * gdn_conv_k, false);
                lw.gdn.a_log = ld.norm_f32(lp + "A_log", static_cast<std::size_t>(gdn_v_heads),
                                           false);
                lw.gdn.dt_bias = ld.norm_f32(lp + "dt_bias",
                                             static_cast<std::size_t>(gdn_v_heads), false);
                lw.gdn.norm_w = ld.norm_f32(lp + "norm.weight",
                                            static_cast<std::size_t>(gdn_hd), false);
                lw.gdn.out = ld.dense(lp + "out_proj.weight", hidden, gdn_val_dim);
                lw.gdn.a_is_neg_exp = false;
                lw.gdn.head_map = kernels::gdn::HeadMap::grouped;
            }
            w->resolved_policy.wproj[static_cast<std::size_t>(il)] =
                lw.gdn.qkv_z.data ? lw.gdn.qkv_z.format : lw.gdn.qkv.format;
            w->resolved_policy.wo[static_cast<std::size_t>(il)] = lw.gdn.out.format;
        }

        const gpu::LayerExpertPlan layer_plan = layer_expert_plan_for(cfg.memory_plan, il, experts);
        const bool on_host = is_layer_host_backed(layer_plan, experts);
        std::vector<cuda::PinnedHost>* host_pool = on_host ? &w->moe_pinned : nullptr;
        const void* w13_host = nullptr;
        const void* w2_host = nullptr;
        if (is_gguf) {
            lw.moe.router_w = ld.bf16_matrix(gp + "ffn_gate_inp.weight", experts, hidden);
            lw.moe.experts = ld.experts_for_layer(il, experts, moe_inter, hidden, {}, host_pool,
                                                  &w13_host, &w2_host);
            lw.moe.shared_gate = ld.dense(gp + "ffn_gate_shexp.weight", sh_inter, hidden);
            lw.moe.shared_up = ld.dense(gp + "ffn_up_shexp.weight", sh_inter, hidden);
            lw.moe.shared_down = ld.dense(gp + "ffn_down_shexp.weight", hidden, sh_inter);
            lw.moe.shared_gate_inp =
                ld.dense(gp + "ffn_gate_inp_shexp.weight", 1, hidden, weights::DenseFormat::bf16);
        } else {
            const bool repack_shared_nvfp4 = !cfg.facts.has_block_scaled_mma && cfg.facts.has_fp8;
            const std::string mp = hp + "mlp.";
            lw.moe.router_w = ld.bf16_matrix(mp + "gate.weight", experts, hidden);
            lw.moe.experts = ld.experts_for_layer(il, experts, moe_inter, hidden, {}, host_pool,
                                                  &w13_host, &w2_host);
            lw.moe.shared_gate = ld.dense(mp + "shared_expert.gate_proj.weight", sh_inter, hidden,
                                          std::nullopt, true, true, repack_shared_nvfp4);
            lw.moe.shared_up = ld.dense(mp + "shared_expert.up_proj.weight", sh_inter, hidden,
                                        std::nullopt, true, true, repack_shared_nvfp4);
            lw.moe.shared_down = ld.dense(mp + "shared_expert.down_proj.weight", hidden, sh_inter,
                                          std::nullopt, true, true, repack_shared_nvfp4);
            lw.moe.shared_gate_inp = ld.dense(mp + "shared_expert_gate.weight", 1, hidden,
                                              weights::DenseFormat::bf16);
        }
        w->resolved_policy.w13_expert[static_cast<std::size_t>(il)] = lw.moe.experts.w13_format;
        w->resolved_policy.w2_expert[static_cast<std::size_t>(il)] = lw.moe.experts.w2_format;
        repack_jobs.push_back(RepackJob{il, w13_host, w2_host, on_host});
        if (((il + 1) % 8) == 0 || il + 1 == model.num_layers) {
            log::progress("load", "done=" + std::to_string(il + 1) +
                                      " total=" + std::to_string(model.num_layers) +
                                      " label=weights");
        }
    }

    const int mtp_idx = model.num_layers;
    if (is_gguf) {
        const std::string mp = "blk." + std::to_string(mtp_idx) + ".";
        w->has_mtp_tensors = bundle.contains(mp + "nextn.eh_proj.weight") &&
                             bundle.contains(mp + "nextn.enorm.weight");
    } else {
        w->has_mtp_tensors =
            (bundle.contains("mtp.fc.weight") ||
             model::detect_ct_nvfp4(bundle, "mtp.fc").has_value()) &&
            bundle.contains("mtp.pre_fc_norm_embedding.weight") &&
            bundle.contains("mtp.layers.0.input_layernorm.weight");
    }

    ld.flush();
    uploader.drain();
    if (lora_stack) {
        lora::verify_all_applied(*lora_stack, lora::Apply::fold, ld.lora_applied_targets(),
                                 "qwen35 load");
        char msg[256];
        std::snprintf(msg, sizeof(msg), "qwen35: folded LoRA into %d dense tensor(s) (%.3f GiB)",
                      ld.lora_tensors(),
                      static_cast<double>(ld.lora_bytes()) /
                          static_cast<double>(std::size_t{1} << 30));
        log::info(msg);
    }
    {
        std::vector<weights::MoeS8tcHostJob> host_jobs;
        host_jobs.reserve(w->layers.size() * 2u);
        for (const RepackJob& job : repack_jobs) {
            repack_moe_s8tc_layer(w->layers[static_cast<std::size_t>(job.layer)].moe.experts,
                                  job.on_host ? &w->moe_pinned : nullptr,
                                  job.on_host ? &host_jobs : nullptr, experts, moe_inter, hidden,
                                  stream);
        }
        weights::repack_moe_s8tc_host_batch(host_jobs);
        cuda::sync_setup(stream);
    }
    init_moe_caches(*w, cfg, model, stream);
    w->heap.trim();
    cuda::sync_setup(stream);
    ld.release_scratch();

    uint64_t h = 14695981039346656037ULL;
    h = math::fnv1a64(&model, sizeof(model), h);
    const std::string path_s = os::path_utf8(cfg.model_path);
    h = math::fnv1a64(path_s, h);
    h = hash_extra_files(h, cfg.extra_weights, pack_ids);
    h = lora::hash_files(h, cfg.loras);
    h = math::hash_combine(h, static_cast<uint64_t>(dense_fmt));
    h = math::hash_combine(h, static_cast<uint64_t>(w->resolved_policy.dense_fp8_repack ? 1 : 0));
    w->hash = h;
    return w;
}

std::unique_ptr<MtpWeights> load_mtp_weights(const RuntimeConfig& cfg, const ModelConfig& model,
                                             Stream stream) {
    log::progress("load", "done=0 total=0 label=mtp drafter");
    checkpoint::Bundle bundle(cfg.model_path, cfg.extra_weights);
    if (cfg.verify_pack && !bundle.verify_all_packs()) {
        throw std::runtime_error("qwen35 mtp load: Pack v3 SHA-256 verification failed");
    }
    const std::vector<std::array<uint8_t, 32>> pack_ids = bundle.pack_ids();
    cuda::Uploader uploader;
    auto w = std::make_unique<MtpWeights>();

    const weights::DenseFormat dense_fmt = resolve_dense_format(cfg);
    const bool dense_fp8_repack = cfg.policy.dense_fp8_repack && cfg.facts.has_fp8;
    WeightLoader ld(bundle, uploader, w->heap, stream, dense_fmt, dense_fp8_repack);

    const int hidden = model.hidden;
    const int q_heads = model.q_heads;
    const int kv_heads = model.kv_heads;
    const int head_dim = model.head_dim;
    const int experts = model.experts;
    const int moe_inter = model.inter_size;
    const int sh_inter = model.shared_inter_size > 0 ? model.shared_inter_size : k_shared_inter;
    const int mtp_idx = model.num_layers;

    LayerWeights& lw = w->layer;
    lw.idx = mtp_idx;
    lw.full_attn = true;

    const int q_rows = q_heads * head_dim * 2;
    const int kv_rows = kv_heads * head_dim;
    if (ld.is_gguf()) {
        const std::string gp = "blk." + std::to_string(mtp_idx) + ".";
        w->enorm = ld.norm_f32(gp + "nextn.enorm.weight", static_cast<std::size_t>(hidden), false);
        w->hnorm = ld.norm_f32(gp + "nextn.hnorm.weight", static_cast<std::size_t>(hidden), false);
        w->eh_proj = ld.dense(gp + "nextn.eh_proj.weight", hidden, 2 * hidden);
        const std::string hnorm_name = bundle.contains(gp + "nextn.shared_head_norm.weight")
                                           ? (gp + "nextn.shared_head_norm.weight")
                                           : "output_norm.weight";
        w->head_norm = ld.norm_f32(hnorm_name, static_cast<std::size_t>(hidden), false);

        lw.input_norm =
            ld.norm_f32(gp + "attn_norm.weight", static_cast<std::size_t>(hidden), false);
        const std::string pnorm = bundle.contains(gp + "post_attention_norm.weight")
                                      ? (gp + "post_attention_norm.weight")
                                      : (gp + "ffn_norm.weight");
        lw.post_norm = ld.norm_f32(pnorm, static_cast<std::size_t>(hidden), false);

        if (bundle.contains(gp + "attn_qkv.weight")) {
            lw.attn.qkv = ld.dense(gp + "attn_qkv.weight", q_rows + 2 * kv_rows, hidden);
        } else {
            lw.attn.q = ld.dense(gp + "attn_q.weight", q_rows, hidden);
            lw.attn.k = ld.dense(gp + "attn_k.weight", kv_rows, hidden);
            lw.attn.v = ld.dense(gp + "attn_v.weight", kv_rows, hidden);
        }
        lw.attn.o = ld.dense(gp + "attn_output.weight", hidden, q_heads * head_dim);
        lw.attn.q_norm =
            ld.norm_f32(gp + "attn_q_norm.weight", static_cast<std::size_t>(head_dim), false);
        lw.attn.k_norm =
            ld.norm_f32(gp + "attn_k_norm.weight", static_cast<std::size_t>(head_dim), false);

        lw.moe.router_w = ld.bf16_matrix(gp + "ffn_gate_inp.weight", experts, hidden);
        lw.moe.experts = ld.experts_for_layer(mtp_idx, experts, moe_inter, hidden);
        lw.moe.shared_gate = ld.dense(gp + "ffn_gate_shexp.weight", sh_inter, hidden);
        lw.moe.shared_up = ld.dense(gp + "ffn_up_shexp.weight", sh_inter, hidden);
        lw.moe.shared_down = ld.dense(gp + "ffn_down_shexp.weight", hidden, sh_inter);
        lw.moe.shared_gate_inp =
            ld.dense(gp + "ffn_gate_inp_shexp.weight", 1, hidden, weights::DenseFormat::bf16);
    } else {
        const std::string lp = "mtp.layers.0.";
        w->enorm = ld.norm_f32("mtp.pre_fc_norm_embedding.weight",
                               static_cast<std::size_t>(hidden), true);
        w->hnorm = ld.norm_f32("mtp.pre_fc_norm_hidden.weight",
                               static_cast<std::size_t>(hidden), true);
        w->eh_proj = ld.dense("mtp.fc.weight", hidden, 2 * hidden);
        const std::string hnorm_name =
            bundle.contains("mtp.norm.weight") ? "mtp.norm.weight" : (ld.hf_prefix() + "norm.weight");
        w->head_norm = ld.norm_f32(hnorm_name, static_cast<std::size_t>(hidden), true);

        lw.input_norm =
            ld.norm_f32(lp + "input_layernorm.weight", static_cast<std::size_t>(hidden), true);
        lw.post_norm = ld.norm_f32(lp + "post_attention_layernorm.weight",
                                   static_cast<std::size_t>(hidden), true);

        const std::string ap = lp + "self_attn.";
        if (ld.can_stack_float({{ap + "q_proj.weight", q_rows},
                                {ap + "k_proj.weight", kv_rows},
                                {ap + "v_proj.weight", kv_rows}})) {
            lw.attn.qkv = ld.load_stacked_float({{ap + "q_proj.weight", q_rows},
                                                 {ap + "k_proj.weight", kv_rows},
                                                 {ap + "v_proj.weight", kv_rows}},
                                                hidden);
        } else if (ld.can_stack_fp8_block({{ap + "q_proj.weight", q_rows},
                                           {ap + "k_proj.weight", kv_rows},
                                           {ap + "v_proj.weight", kv_rows}},
                                          hidden)) {
            lw.attn.qkv = ld.load_stacked_fp8_block({{ap + "q_proj.weight", q_rows},
                                                     {ap + "k_proj.weight", kv_rows},
                                                     {ap + "v_proj.weight", kv_rows}},
                                                    hidden);
        } else {
            lw.attn.q = ld.dense(ap + "q_proj.weight", q_rows, hidden);
            lw.attn.k = ld.dense(ap + "k_proj.weight", kv_rows, hidden);
            lw.attn.v = ld.dense(ap + "v_proj.weight", kv_rows, hidden);
        }
        lw.attn.o = ld.dense(ap + "o_proj.weight", hidden, q_heads * head_dim);
        lw.attn.q_norm =
            ld.norm_f32(ap + "q_norm.weight", static_cast<std::size_t>(head_dim), true);
        lw.attn.k_norm =
            ld.norm_f32(ap + "k_norm.weight", static_cast<std::size_t>(head_dim), true);

        const std::string mp = lp + "mlp.";
        lw.moe.router_w = ld.bf16_matrix(mp + "gate.weight", experts, hidden);
        lw.moe.experts = ld.experts_for_layer(0, experts, moe_inter, hidden, lp);
        lw.moe.shared_gate = ld.dense(mp + "shared_expert.gate_proj.weight", sh_inter, hidden);
        lw.moe.shared_up = ld.dense(mp + "shared_expert.up_proj.weight", sh_inter, hidden);
        lw.moe.shared_down = ld.dense(mp + "shared_expert.down_proj.weight", hidden, sh_inter);
        lw.moe.shared_gate_inp =
            ld.dense(mp + "shared_expert_gate.weight", 1, hidden, weights::DenseFormat::bf16);
    }

    ld.flush();
    uploader.drain();
    repack_moe_s8tc_layer(w->layer.moe.experts, nullptr, nullptr, experts, moe_inter, hidden,
                          stream);
    w->heap.trim();
    cuda::sync_setup(stream);
    ld.release_scratch();

    uint64_t h = 14695981039346656037ULL;
    h = math::fnv1a64(&model, sizeof(model), h);
    const std::string path_s = os::path_utf8(cfg.model_path);
    h = math::fnv1a64(path_s, h);
    h = hash_extra_files(h, cfg.extra_weights, pack_ids);
    h = math::fnv1a64(&mtp_idx, sizeof(mtp_idx), h);
    w->hash = h;
    return w;
}

}  // namespace seppia::models::qwen35
