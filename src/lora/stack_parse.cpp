#include "lora/stack_types.h"

#include "core/check.h"
#include "core/checkpoint.h"
#include "core/os.h"
#include "lora/lora_internal.cuh"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace seppia::lora::detail {
namespace {

constexpr std::size_t k_role_count = static_cast<std::size_t>(KeyRole::dora_scale) + 1;

constexpr std::size_t role_idx(KeyRole r) noexcept { return static_cast<std::size_t>(r); }

bool is_adapter_storage(weights::Storage s) noexcept {
    return s == weights::Storage::f32 || s == weights::Storage::f16 ||
           s == weights::Storage::bf16 || s == weights::Storage::fp8_e4m3;
}

bool is_gguf_float_storage(weights::Storage s) noexcept {
    return s == weights::Storage::f32 || s == weights::Storage::f16 ||
           s == weights::Storage::bf16;
}

std::string format_shape(std::span<const int64_t> shape) {
    std::string out = "[";
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) out += ", ";
        out += std::to_string(shape[i]);
    }
    out += "]";
    return out;
}

std::string dot_to_under(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (const char c : sv) out.push_back(c == '.' ? '_' : c);
    return out;
}

struct TargetMatch {
    const Linear* linear = nullptr;
    int row_offset = 0;
    bool swap_up_halves = false;
    bool from_alias = false;
};

struct StemGroup {
    TargetMatch target{};
    std::string adapter_name;
    std::array<std::string, k_role_count> tensors{};
    std::string peft_alpha;

    bool has(KeyRole r) const noexcept { return !tensors[role_idx(r)].empty(); }
    const std::string& at(KeyRole r) const noexcept { return tensors[role_idx(r)]; }
};

void check_out_rows(const std::string& where, int actual, const Linear& lin, int row_offset,
                    bool from_alias) {
    if (from_alias) {
        if (row_offset < 0 || actual < 1 || static_cast<int64_t>(row_offset) + actual > lin.rows) {
            throw std::runtime_error(where + "sliced rows " + std::to_string(actual) +
                                     " at row_offset " + std::to_string(row_offset) +
                                     " exceeds [" + std::to_string(lin.rows) + ", " +
                                     std::to_string(lin.cols) + "]");
        }
        return;
    }
    const bool exact = (actual == lin.rows);
    const bool prefix = (lin.base_rows > 0 && lin.rows > lin.base_rows && actual == lin.base_rows);
    if (!exact && !prefix) {
        throw std::runtime_error(where + "output rows " + std::to_string(actual) +
                                 " does not match linear [" + std::to_string(lin.rows) + ", " +
                                 std::to_string(lin.cols) + "]");
    }
}

void check_2d_storage(const std::string& where, const std::string& name,
                      const safetensors::TensorInfo& v) {
    if (!v.storage.has_value() || !is_adapter_storage(*v.storage)) {
        throw std::runtime_error(where + "tensor '" + name + "' has unsupported dtype " +
                                 v.dtype_name);
    }
    if (v.shape.size() != 2 || v.shape[0] < 1 || v.shape[1] < 1) {
        throw std::runtime_error(where + "tensor '" + name + "' has shape " +
                                 format_shape(v.shape) + ", expected 2-D");
    }
}

void check_tucker_1x1(const std::string& where, const std::string& name,
                      const safetensors::TensorInfo& v) {
    if (!v.storage.has_value() || !is_adapter_storage(*v.storage)) {
        throw std::runtime_error(where + "tensor '" + name + "' has unsupported dtype " +
                                 v.dtype_name);
    }
    const bool ok2 = v.shape.size() == 2 && v.shape[0] >= 1 && v.shape[1] >= 1;
    const bool ok4 = v.shape.size() == 4 && v.shape[0] >= 1 && v.shape[1] >= 1 &&
                     v.shape[2] == 1 && v.shape[3] == 1;
    if (!ok2 && !ok4) {
        throw std::runtime_error(where + "Tucker tensor '" + name + "' has shape " +
                                 format_shape(v.shape) + ", expected [r_a, r_b] or [r_a, r_b, 1, 1]");
    }
}

bool is_overlay_tensor(std::string_view name, const KeyPolicy& policy,
                       const std::unordered_map<std::string, const Linear*>& by_key) {
    if (policy.is_overlay && policy.is_overlay(policy.ctx, name)) return true;
    const std::string_view bare = strip_prefixes(name);
    for (const std::string_view sfx : {".weight", ".weight_scale", ".comfy_quant"}) {
        if (!bare.ends_with(sfx)) continue;
        if (by_key.contains(std::string(bare.substr(0, bare.size() - sfx.size())))) return true;
    }
    return false;
}

const Linear* lookup_linear(const std::unordered_map<std::string, const Linear*>& by_key,
                            std::string_view key) {
    if (const auto it = by_key.find(std::string(key)); it != by_key.end()) return it->second;
    const std::string_view bare = strip_prefixes(key);
    if (bare != key) {
        if (const auto it = by_key.find(std::string(bare)); it != by_key.end()) return it->second;
    }
    return nullptr;
}

TargetMatch resolve_target(std::string_view raw_stem,
                           const std::unordered_map<std::string, const Linear*>& by_key,
                           const KeyPolicy& policy) {
    const std::string_view canonical = strip_prefixes(raw_stem);
    if (const Linear* lin = lookup_linear(by_key, canonical)) return {lin, 0, false, false};
    if (canonical != raw_stem) {
        if (const Linear* lin = lookup_linear(by_key, raw_stem)) return {lin, 0, false, false};
    }
    if (policy.alias) {
        std::optional<Alias> alias = policy.alias(policy.ctx, canonical);
        if (!alias && canonical != raw_stem) alias = policy.alias(policy.ctx, raw_stem);
        if (alias) {
            if (const Linear* lin = lookup_linear(by_key, alias->target_key)) {
                return {lin, alias->row_offset, alias->swap_up_halves, true};
            }
        }
    }
    return {};
}

void record_skip(FileStats& st, const std::string& name, uint64_t numel) {
    ++st.skipped_tensors;
    st.skipped_params += numel;
    if (st.skipped_samples.size() < 3) st.skipped_samples.push_back(name);
}

void validate_dora(const std::string& where, const safetensors::File& map, const std::string& name,
                   int out_rows, int in_cols, bool& input_axis, int& elems) {
    const safetensors::TensorInfo& v = map.require(name);
    if (!v.storage.has_value() || !is_adapter_storage(*v.storage)) {
        throw std::runtime_error(where + "dora_scale '" + name + "' has unsupported dtype " +
                                 v.dtype_name);
    }
    const bool out_1d = v.shape.size() == 1 && v.shape[0] == out_rows;
    const bool out_2d = v.shape.size() == 2 && v.shape[0] == out_rows && v.shape[1] == 1;
    const bool out_4d = v.shape.size() == 4 && v.shape[0] == out_rows && v.shape[1] == 1 &&
                        v.shape[2] == 1 && v.shape[3] == 1;
    const bool in_2d = v.shape.size() == 2 && v.shape[0] == 1 && v.shape[1] == in_cols;
    if (out_1d || out_2d || out_4d) {
        input_axis = false;
        elems = out_rows;
    } else if (in_2d) {
        input_axis = true;
        elems = in_cols;
    } else {
        throw std::runtime_error(where + "dora_scale '" + name + "' has shape " +
                                 format_shape(v.shape) + ", expected [" +
                                 std::to_string(out_rows) + "] or [1, " +
                                 std::to_string(in_cols) + "]");
    }
    for (const float x : map.read_f32(name)) {
        if (!std::isfinite(x)) {
            throw std::runtime_error(where + "non-finite value in dora_scale '" + name + "'");
        }
    }
}

void check_3d_storage(const std::string& where, const std::string& name,
                      const safetensors::TensorInfo& v) {
    if (!v.storage.has_value() || !is_adapter_storage(*v.storage)) {
        throw std::runtime_error(where + "tensor '" + name + "' has unsupported dtype " +
                                 v.dtype_name);
    }
    if (v.shape.size() != 3 || v.shape[0] < 1 || v.shape[1] < 1 || v.shape[2] < 1) {
        throw std::runtime_error(where + "tensor '" + name + "' has shape " + format_shape(v.shape) +
                                 ", expected 3-D [experts, rows, cols]");
    }
}

void parse_lora_entry(const std::string& where, const safetensors::File& map, const StemGroup& g,
                      const Linear& lin, std::optional<double> tensor_alpha,
                      std::optional<double> cfg_alpha, std::optional<double> meta_alpha,
                      bool use_rslora, float strength, Entry& e) {
    if (!g.has(KeyRole::lora_down) || !g.has(KeyRole::lora_up)) {
        throw std::runtime_error(where + "incomplete LoRA pair (missing down or up weight)");
    }
    const safetensors::TensorInfo& va = map.require(g.at(KeyRole::lora_down));
    const safetensors::TensorInfo& vb = map.require(g.at(KeyRole::lora_up));

    int rank_in = 0;
    int rank_out = 0;
    int out_rows = 0;
    if (lin.experts > 0) {
        check_3d_storage(where, g.at(KeyRole::lora_down), va);
        check_3d_storage(where, g.at(KeyRole::lora_up), vb);
        const int ea = static_cast<int>(va.shape[0]);
        const int eb = static_cast<int>(vb.shape[0]);
        if ((ea != lin.experts && ea != 1) || (eb != lin.experts && eb != 1)) {
            throw std::runtime_error(where + "batched expert count mismatch: lora_A=" +
                                     format_shape(va.shape) + " lora_B=" + format_shape(vb.shape) +
                                     ", expected experts=" + std::to_string(lin.experts) + " or 1");
        }
        if (va.shape[2] != lin.cols) {
            throw std::runtime_error(where + "lora_A is " + format_shape(va.shape) +
                                     ", expected [experts|1, rank, " + std::to_string(lin.cols) +
                                     "]");
        }
        if (g.has(KeyRole::lora_mid) || g.has(KeyRole::dora_scale) || g.target.swap_up_halves) {
            throw std::runtime_error(where +
                                     "3-D batched MoE LoRA does not support lora_mid/DoRA/swap");
        }
        rank_in = static_cast<int>(va.shape[1]);
        out_rows = static_cast<int>(vb.shape[1]);
        rank_out = static_cast<int>(vb.shape[2]);
        e.a_experts = ea;
        e.b_experts = eb;
    } else {
        check_2d_storage(where, g.at(KeyRole::lora_down), va);
        check_2d_storage(where, g.at(KeyRole::lora_up), vb);
        if (va.shape[1] != lin.cols) {
            throw std::runtime_error(where + "lora_A is " + format_shape(va.shape) +
                                     ", expected [rank, " + std::to_string(lin.cols) + "]");
        }
        rank_in = static_cast<int>(va.shape[0]);
        out_rows = static_cast<int>(vb.shape[0]);
        rank_out = static_cast<int>(vb.shape[1]);
    }

    check_out_rows(where, out_rows, lin, g.target.row_offset, g.target.from_alias);
    if (g.has(KeyRole::lora_mid)) {
        const safetensors::TensorInfo& vm = map.require(g.at(KeyRole::lora_mid));
        check_tucker_1x1(where, g.at(KeyRole::lora_mid), vm);
        if (vm.shape[0] != rank_out || vm.shape[1] != rank_in) {
            throw std::runtime_error(where + "lora_mid shape " + format_shape(vm.shape) +
                                     " disagrees with ranks");
        }
        e.t2 = g.at(KeyRole::lora_mid);
    } else if (rank_in != rank_out) {
        throw std::runtime_error(where + "lora_B rank " + std::to_string(rank_out) +
                                 " != lora_A rank " + std::to_string(rank_in));
    }
    const double alpha =
        tensor_alpha.value_or(cfg_alpha.value_or(meta_alpha.value_or(static_cast<double>(rank_in))));
    const double denom = use_rslora ? std::sqrt(static_cast<double>(rank_in))
                                    : static_cast<double>(rank_in);
    e.kind = AdapterKind::lora;
    e.out_rows = out_rows;
    e.rank = rank_out;
    e.rank_in = rank_in;
    e.alpha_scale = static_cast<float>(alpha / denom);
    e.scale = static_cast<float>(static_cast<double>(strength) * (alpha / denom));
    e.t0 = g.at(KeyRole::lora_down);
    e.t1 = g.at(KeyRole::lora_up);
}

void parse_kron_entry(const std::string& where, const safetensors::File& map, const StemGroup& g,
                      const Linear& lin, std::optional<double> tensor_alpha, float strength,
                      Entry& e) {
    const bool w1_dir = g.has(KeyRole::lokr_w1);
    const bool w1_dec = g.has(KeyRole::lokr_w1_a) || g.has(KeyRole::lokr_w1_b);
    const bool w2_dir = g.has(KeyRole::lokr_w2);
    const bool w2_dec =
        g.has(KeyRole::lokr_w2_a) || g.has(KeyRole::lokr_w2_b) || g.has(KeyRole::lokr_t2);
    if ((w1_dir == w1_dec) || (w2_dir == w2_dec) ||
        (w1_dec && (!g.has(KeyRole::lokr_w1_a) || !g.has(KeyRole::lokr_w1_b))) ||
        (w2_dec && (!g.has(KeyRole::lokr_w2_a) || !g.has(KeyRole::lokr_w2_b)))) {
        throw std::runtime_error(where + "incomplete or conflicting LoKr tensors");
    }
    int dim = 0;
    if (w1_dir) {
        const safetensors::TensorInfo& v = map.require(g.at(KeyRole::lokr_w1));
        check_2d_storage(where, g.at(KeyRole::lokr_w1), v);
        e.r1 = static_cast<int>(v.shape[0]);
        e.c1 = static_cast<int>(v.shape[1]);
        e.t0 = g.at(KeyRole::lokr_w1);
    } else {
        const safetensors::TensorInfo& va = map.require(g.at(KeyRole::lokr_w1_a));
        const safetensors::TensorInfo& vb = map.require(g.at(KeyRole::lokr_w1_b));
        check_2d_storage(where, g.at(KeyRole::lokr_w1_a), va);
        check_2d_storage(where, g.at(KeyRole::lokr_w1_b), vb);
        if (va.shape[1] != vb.shape[0]) {
            throw std::runtime_error(where + "lokr_w1_a/b inner rank mismatch");
        }
        e.r1 = static_cast<int>(va.shape[0]);
        e.c1 = static_cast<int>(vb.shape[1]);
        dim = static_cast<int>(vb.shape[0]);
        e.t2 = g.at(KeyRole::lokr_w1_a);
        e.t3 = g.at(KeyRole::lokr_w1_b);
    }
    if (w2_dir) {
        const safetensors::TensorInfo& v = map.require(g.at(KeyRole::lokr_w2));
        check_2d_storage(where, g.at(KeyRole::lokr_w2), v);
        e.r2 = static_cast<int>(v.shape[0]);
        e.c2 = static_cast<int>(v.shape[1]);
        e.t1 = g.at(KeyRole::lokr_w2);
    } else {
        const safetensors::TensorInfo& va = map.require(g.at(KeyRole::lokr_w2_a));
        const safetensors::TensorInfo& vb = map.require(g.at(KeyRole::lokr_w2_b));
        check_2d_storage(where, g.at(KeyRole::lokr_w2_a), va);
        check_2d_storage(where, g.at(KeyRole::lokr_w2_b), vb);
        if (g.has(KeyRole::lokr_t2)) {
            const safetensors::TensorInfo& vt = map.require(g.at(KeyRole::lokr_t2));
            check_tucker_1x1(where, g.at(KeyRole::lokr_t2), vt);
            if (va.shape[0] != vt.shape[0] || vb.shape[0] != vt.shape[1]) {
                throw std::runtime_error(where + "lokr_t2 shape disagrees with lokr_w2_a/b");
            }
            e.r2 = static_cast<int>(va.shape[1]);
            e.c2 = static_cast<int>(vb.shape[1]);
            dim = static_cast<int>(vb.shape[0]);
            e.t6 = g.at(KeyRole::lokr_t2);
        } else {
            if (va.shape[1] != vb.shape[0]) {
                throw std::runtime_error(where + "lokr_w2_a/b inner rank mismatch");
            }
            e.r2 = static_cast<int>(va.shape[0]);
            e.c2 = static_cast<int>(vb.shape[1]);
            dim = static_cast<int>(vb.shape[0]);
        }
        e.t4 = g.at(KeyRole::lokr_w2_a);
        e.t5 = g.at(KeyRole::lokr_w2_b);
    }
    if (static_cast<int64_t>(e.c1) * e.c2 != lin.cols) {
        throw std::runtime_error(where + "LoKr input cols mismatch");
    }
    const int64_t kron_rows = static_cast<int64_t>(e.r1) * e.r2;
    if (kron_rows <= 0 || kron_rows > lin.rows) {
        throw std::runtime_error(where + "LoKr output rows exceed linear");
    }
    check_out_rows(where, static_cast<int>(kron_rows), lin, g.target.row_offset,
                   g.target.from_alias);
    if (e.swap_up_halves && (kron_rows % 2 != 0)) {
        throw std::runtime_error(where + "LoKr swap_up_halves requires even output rows");
    }
    const double alpha_sc =
        (dim > 0 && tensor_alpha) ? (*tensor_alpha / static_cast<double>(dim)) : 1.0;
    e.kind = AdapterKind::kron;
    e.out_rows = static_cast<int>(kron_rows);
    e.alpha_scale = static_cast<float>(alpha_sc);
    e.scale = static_cast<float>(static_cast<double>(strength) * alpha_sc);
}

void parse_loha_entry(const std::string& where, const safetensors::File& map, const StemGroup& g,
                      const Linear& lin, std::optional<double> tensor_alpha, float strength,
                      Entry& e) {
    if (!g.has(KeyRole::hada_w1_a) || !g.has(KeyRole::hada_w1_b) || !g.has(KeyRole::hada_w2_a) ||
        !g.has(KeyRole::hada_w2_b) || (g.has(KeyRole::hada_t1) != g.has(KeyRole::hada_t2))) {
        throw std::runtime_error(where + "incomplete LoHa tensors");
    }
    const safetensors::TensorInfo& w1a = map.require(g.at(KeyRole::hada_w1_a));
    const safetensors::TensorInfo& w1b = map.require(g.at(KeyRole::hada_w1_b));
    const safetensors::TensorInfo& w2a = map.require(g.at(KeyRole::hada_w2_a));
    const safetensors::TensorInfo& w2b = map.require(g.at(KeyRole::hada_w2_b));
    check_2d_storage(where, g.at(KeyRole::hada_w1_a), w1a);
    check_2d_storage(where, g.at(KeyRole::hada_w1_b), w1b);
    check_2d_storage(where, g.at(KeyRole::hada_w2_a), w2a);
    check_2d_storage(where, g.at(KeyRole::hada_w2_b), w2b);
    int out_rows = 0;
    if (g.has(KeyRole::hada_t1)) {
        const safetensors::TensorInfo& t1 = map.require(g.at(KeyRole::hada_t1));
        const safetensors::TensorInfo& t2 = map.require(g.at(KeyRole::hada_t2));
        check_tucker_1x1(where, g.at(KeyRole::hada_t1), t1);
        check_tucker_1x1(where, g.at(KeyRole::hada_t2), t2);
        if (w1a.shape[0] != t1.shape[0] || w1b.shape[0] != t1.shape[1] ||
            w1b.shape[1] != lin.cols || w2a.shape[0] != t2.shape[0] ||
            w2b.shape[0] != t2.shape[1] || w2b.shape[1] != lin.cols ||
            w1a.shape[1] != w2a.shape[1]) {
            throw std::runtime_error(where + "Tucker LoHa shape mismatch");
        }
        out_rows = static_cast<int>(w1a.shape[1]);
        e.loha_r1 = static_cast<int>(w1b.shape[0]);
        e.loha_r2 = static_cast<int>(w2b.shape[0]);
        e.t4 = g.at(KeyRole::hada_t1);
        e.t5 = g.at(KeyRole::hada_t2);
    } else {
        if (w1a.shape[1] != w1b.shape[0] || w1b.shape[1] != lin.cols ||
            w2a.shape[1] != w2b.shape[0] || w2b.shape[1] != lin.cols ||
            w1a.shape[0] != w2a.shape[0]) {
            throw std::runtime_error(where + "LoHa shape mismatch");
        }
        out_rows = static_cast<int>(w1a.shape[0]);
        e.loha_r1 = static_cast<int>(w1b.shape[0]);
        e.loha_r2 = static_cast<int>(w2b.shape[0]);
    }
    check_out_rows(where, out_rows, lin, g.target.row_offset, g.target.from_alias);
    const double alpha_sc = tensor_alpha ? (*tensor_alpha / static_cast<double>(e.loha_r1)) : 1.0;
    e.kind = AdapterKind::loha;
    e.out_rows = out_rows;
    e.alpha_scale = static_cast<float>(alpha_sc);
    e.scale = static_cast<float>(static_cast<double>(strength) * alpha_sc);
    e.t0 = g.at(KeyRole::hada_w1_a);
    e.t1 = g.at(KeyRole::hada_w1_b);
    e.t2 = g.at(KeyRole::hada_w2_a);
    e.t3 = g.at(KeyRole::hada_w2_b);
}

std::filesystem::path resolve_adapter_path(const std::filesystem::path& path) {
    std::error_code ec;
    if (std::filesystem::is_directory(path, ec)) {
        const std::filesystem::path candidate = path / "adapter_model.safetensors";
        if (std::filesystem::is_regular_file(candidate, ec)) return candidate;
        throw std::runtime_error(os::path_utf8(path) +
                                 ": LoRA directory does not contain adapter_model.safetensors");
    }
    return path;
}

double read_gguf_alpha(const gguf::File& gf, const std::filesystem::path& path) {
    double alpha = 0.0;
    if (const auto v_f64 = gf.kv_f64("adapter.lora.alpha")) {
        alpha = *v_f64;
    } else if (const auto v_i64 = gf.kv_i64("adapter.lora.alpha")) {
        alpha = static_cast<double>(*v_i64);
    } else if (const auto v_u64 = gf.kv_u64("adapter.lora.alpha")) {
        alpha = static_cast<double>(*v_u64);
    }
    if (!std::isfinite(alpha) || alpha < 0.0) {
        throw std::runtime_error(os::path_utf8(path) + ": invalid adapter.lora.alpha");
    }
    return alpha;
}

ParsedAdapter parse_gguf_file(std::size_t file_idx, const File& file,
                              const std::filesystem::path& resolved_path,
                              const std::unordered_map<std::string, const Linear*>& by_key,
                              const KeyPolicy& policy) {
    ParsedAdapter out{};
    out.resolved_path = resolved_path;
    out.source.gf = std::make_unique<gguf::File>(resolved_path);
    const gguf::File& gf = *out.source.gf;
    const std::string ps = os::path_utf8(resolved_path);
    SEPPIA_CHECK(gf.kv_string("general.type") == std::optional<std::string_view>("adapter") &&
                     gf.kv_string("adapter.type") == std::optional<std::string_view>("lora"),
                 ps + ": not a llama.cpp LoRA adapter GGUF");
    if (!policy.expected_arch.empty()) {
        const auto got = gf.kv_string("general.architecture");
        SEPPIA_CHECK(got == std::optional<std::string_view>(policy.expected_arch),
                     ps + ": LoRA architecture '" +
                         (got ? std::string(*got) : std::string("<missing>")) +
                         "' does not match model '" + policy.expected_arch + "'");
    }
    const double alpha = read_gguf_alpha(gf, resolved_path);
    bool claimed_by_policy = false;

    std::unordered_map<std::string, StemGroup> groups;
    std::vector<std::string> stem_order;
    for (const gguf::TensorInfo& ti : gf.tensors()) {
        const std::string_view nm = ti.name;
        KeyRole role = KeyRole::lora_down;
        std::string_view stem;
        if (nm.ends_with(".lora_a") && nm.size() > 7) {
            stem = nm.substr(0, nm.size() - 7);
            role = KeyRole::lora_down;
        } else if (nm.ends_with(".lora_b") && nm.size() > 7) {
            stem = nm.substr(0, nm.size() - 7);
            role = KeyRole::lora_up;
        } else {
            if (is_overlay_tensor(nm, policy, by_key) ||
                (policy.is_external_adapter && policy.is_external_adapter(policy.ctx, nm))) {
                claimed_by_policy = true;
                continue;
            }
            record_skip(out.stats, ti.name, static_cast<uint64_t>(ti.numel()));
            continue;
        }
        const TargetMatch match = resolve_target(stem, by_key, policy);
        if (!match.linear) {
            if ((policy.is_overlay && policy.is_overlay(policy.ctx, nm)) ||
                (policy.is_external_adapter && policy.is_external_adapter(policy.ctx, nm))) {
                claimed_by_policy = true;
                continue;
            }
            record_skip(out.stats, ti.name, static_cast<uint64_t>(ti.numel()));
            continue;
        }
        const std::string stem_key(stem);
        auto [git, inserted] = groups.try_emplace(stem_key);
        if (inserted) {
            git->second.target = match;
            stem_order.push_back(stem_key);
        }
        std::string& slot = git->second.tensors[role_idx(role)];
        if (!slot.empty()) {
            throw std::runtime_error(ps + ": duplicate tensor '" + ti.name + "'");
        }
        slot = ti.name;
    }

    for (const std::string& stem : stem_order) {
        const StemGroup& g = groups.at(stem);
        const Linear& lin = *g.target.linear;
        const std::string where = ps + ": key '" + stem + "': ";
        if (!g.has(KeyRole::lora_down) || !g.has(KeyRole::lora_up)) {
            throw std::runtime_error(where + "incomplete GGUF LoRA pair");
        }
        const gguf::TensorInfo& ta = gf.require(g.at(KeyRole::lora_down));
        const gguf::TensorInfo& tb = gf.require(g.at(KeyRole::lora_up));
        SEPPIA_CHECK(is_gguf_float_storage(ta.storage) && is_gguf_float_storage(tb.storage),
                     where + "GGUF LoRA tensors must be F32, F16, or BF16");
        int cols = 0;
        int rank_a = 0;
        int a_experts = 0;
        int rank_b = 0;
        int rows = 0;
        int b_experts = 0;
        if (lin.experts > 0) {
            if (ta.ne.size() != 3 || tb.ne.size() != 3) {
                throw std::runtime_error(where + "batched MoE GGUF LoRA requires 3-D tensors");
            }
            cols = static_cast<int>(ta.ne[0]);
            rank_a = static_cast<int>(ta.ne[1]);
            a_experts = static_cast<int>(ta.ne[2]);
            rank_b = static_cast<int>(tb.ne[0]);
            rows = static_cast<int>(tb.ne[1]);
            b_experts = static_cast<int>(tb.ne[2]);
            SEPPIA_CHECK((a_experts == lin.experts || a_experts == 1) &&
                             (b_experts == lin.experts || b_experts == 1),
                         where + "GGUF batched expert count mismatch");
        } else {
            if (ta.ne.size() == 2) {
                cols = static_cast<int>(ta.ne[0]);
                rank_a = static_cast<int>(ta.ne[1]);
            } else if (ta.ne.size() == 1) {
                cols = static_cast<int>(ta.ne[0]);
                rank_a = 1;
            } else {
                throw std::runtime_error(where + "lora_a has shape " + format_shape(ta.ne) +
                                         ", expected [cols, rank] or [cols]");
            }
            if (tb.ne.size() == 2) {
                rank_b = static_cast<int>(tb.ne[0]);
                rows = static_cast<int>(tb.ne[1]);
            } else if (tb.ne.size() == 1 && rank_a == 1) {
                rank_b = 1;
                rows = static_cast<int>(tb.ne[0]);
            } else {
                throw std::runtime_error(where + "lora_b has shape " + format_shape(tb.ne) +
                                         ", expected [rank, rows]");
            }
        }
        SEPPIA_CHECK(rank_a > 0 && rank_a == rank_b && cols == lin.cols,
                     where + "LoRA shape mismatch: lora_a=" + format_shape(ta.ne) +
                         " lora_b=" + format_shape(tb.ne) + " target=[" +
                         std::to_string(lin.rows) + ", " + std::to_string(lin.cols) + "]");
        check_out_rows(where, rows, lin, g.target.row_offset, g.target.from_alias);

        const double alpha_sc = alpha > 0.0 ? (alpha / static_cast<double>(rank_a)) : 1.0;
        Entry e{};
        e.file_idx = file_idx;
        e.kind = AdapterKind::lora;
        e.row_offset = g.target.row_offset;
        e.out_rows = rows;
        e.in_cols = lin.cols;
        e.swap_up_halves = g.target.swap_up_halves;
        e.alpha_scale = static_cast<float>(alpha_sc);
        e.strength = file.strength;
        e.scale = static_cast<float>(static_cast<double>(file.strength) * alpha_sc);
        e.rank = rank_a;
        e.rank_in = rank_a;
        e.a_experts = a_experts;
        e.b_experts = b_experts;
        e.t0 = ta.name;
        e.t1 = tb.name;

        out.entries.emplace_back(std::string(strip_prefixes(lin.key)), std::move(e));
        ++out.stats.matched_adapters;
        out.stats.matched_params +=
            static_cast<uint64_t>(ta.numel()) + static_cast<uint64_t>(tb.numel());
    }

    if (out.stats.matched_adapters == 0 && !claimed_by_policy) {
        throw std::runtime_error(
            ps + ": 0 adapter tensors matched the model (skipped " +
            std::to_string(out.stats.skipped_tensors) + " tensors" +
            (out.stats.skipped_samples.empty() ? ""
                                               : (", e.g. " + join_samples(out.stats.skipped_samples))) +
            "); check model architecture");
    }
    return out;
}

ParsedAdapter parse_safetensors_file(std::size_t file_idx, const File& file,
                                     const std::filesystem::path& resolved_path,
                                     const std::unordered_map<std::string, const Linear*>& by_key,
                                     const KeyPolicy& policy) {
    ParsedAdapter out{};
    out.resolved_path = resolved_path;
    out.source.st = std::make_unique<safetensors::File>(resolved_path);
    const AdapterConfig cfg = read_adapter_config(resolved_path);
    const safetensors::File& map = *out.source.st;
    const std::optional<double> meta_alpha = metadata_alpha(map, resolved_path);
    const std::string ps = os::path_utf8(resolved_path);
    bool claimed_by_policy = false;

    std::unordered_map<std::string, StemGroup> groups;
    std::vector<std::string> stem_order;
    std::vector<std::pair<std::string, ParsedKey>> alphas;

    for (const safetensors::TensorInfo& ti : map.tensors()) {
        const std::string& name = ti.name;
        const std::optional<ParsedKey> pk = parse_adapter_key(name);
        if (!pk) {
            if (is_overlay_tensor(name, policy, by_key) ||
                (policy.is_external_adapter && policy.is_external_adapter(policy.ctx, name))) {
                claimed_by_policy = true;
                continue;
            }
            record_skip(out.stats, name, static_cast<uint64_t>(ti.numel()));
            continue;
        }
        if (pk->role == KeyRole::alpha) {
            alphas.emplace_back(name, *pk);
            continue;
        }
        const TargetMatch match = resolve_target(pk->stem, by_key, policy);
        if (!match.linear) {
            if ((policy.is_overlay && policy.is_overlay(policy.ctx, name)) ||
                (policy.is_external_adapter && policy.is_external_adapter(policy.ctx, name))) {
                claimed_by_policy = true;
                continue;
            }
            record_skip(out.stats, name, static_cast<uint64_t>(ti.numel()));
            continue;
        }
        const std::string stem_key(pk->stem);
        auto [git, inserted] = groups.try_emplace(stem_key);
        if (inserted) {
            git->second.target = match;
            stem_order.push_back(stem_key);
        }
        StemGroup& g = git->second;
        if (!pk->adapter_name.empty()) {
            if (g.adapter_name.empty()) {
                g.adapter_name = std::string(pk->adapter_name);
            } else if (g.adapter_name != pk->adapter_name) {
                throw std::runtime_error(ps + ": stem '" + stem_key +
                                         "' has conflicting PEFT adapters '" + g.adapter_name +
                                         "' and '" + std::string(pk->adapter_name) + "'");
            }
        }
        std::string& slot = g.tensors[role_idx(pk->role)];
        if (!slot.empty()) {
            throw std::runtime_error(ps + ": duplicate tensor '" + name + "' (conflicts with '" +
                                     slot + "')");
        }
        slot = name;
    }

    for (const auto& [name, pk] : alphas) {
        if (const auto git = groups.find(std::string(pk.stem)); git != groups.end()) {
            git->second.tensors[role_idx(KeyRole::alpha)] = name;
            continue;
        }
        if (const std::size_t dot = pk.stem.rfind('.'); dot != std::string_view::npos) {
            const std::string base(pk.stem.substr(0, dot));
            if (const auto git = groups.find(base);
                git != groups.end() && !git->second.adapter_name.empty() &&
                git->second.adapter_name == pk.stem.substr(dot + 1)) {
                git->second.peft_alpha = name;
                continue;
            }
        }
        if (resolve_target(pk.stem, by_key, policy).linear != nullptr) {
            throw std::runtime_error(ps + ": orphaned .alpha tensor '" + name +
                                     "' on matched linear");
        }
        if (policy.is_external_adapter && policy.is_external_adapter(policy.ctx, name)) {
            claimed_by_policy = true;
            continue;
        }
        record_skip(out.stats, name, static_cast<uint64_t>(map.require(name).numel()));
    }

    for (const std::string& stem : stem_order) {
        const StemGroup& g = groups.at(stem);
        const Linear& lin = *g.target.linear;
        const std::string bare_target(strip_prefixes(lin.key));
        const std::string where = ps + ": key '" + stem + "': ";

        const bool has_lora =
            g.has(KeyRole::lora_down) || g.has(KeyRole::lora_up) || g.has(KeyRole::lora_mid);
        const bool has_kron = g.has(KeyRole::lokr_w1) || g.has(KeyRole::lokr_w2) ||
                              g.has(KeyRole::lokr_w1_a) || g.has(KeyRole::lokr_w1_b) ||
                              g.has(KeyRole::lokr_w2_a) || g.has(KeyRole::lokr_w2_b) ||
                              g.has(KeyRole::lokr_t2);
        const bool has_loha = g.has(KeyRole::hada_w1_a) || g.has(KeyRole::hada_w1_b) ||
                              g.has(KeyRole::hada_w2_a) || g.has(KeyRole::hada_w2_b) ||
                              g.has(KeyRole::hada_t1) || g.has(KeyRole::hada_t2);
        const bool has_diff = g.has(KeyRole::diff);
        const bool has_diff_b = g.has(KeyRole::diff_b);
        const int family_count =
            static_cast<int>(has_lora) + static_cast<int>(has_kron) +
            static_cast<int>(has_loha) + static_cast<int>(has_diff);
        if (family_count > 1) {
            throw std::runtime_error(where + "conflicting adapter types on the same linear");
        }
        if (family_count == 0 && !has_diff_b) {
            throw std::runtime_error(where + "orphaned modifier tensor without adapter weights");
        }
        if (g.has(KeyRole::dora_scale) && family_count == 0) {
            throw std::runtime_error(where + "orphaned dora_scale without adapter weights");
        }
        if ((!g.peft_alpha.empty() || g.has(KeyRole::alpha)) && family_count == 0) {
            throw std::runtime_error(where + "orphaned .alpha without adapter weights");
        }

        std::optional<double> tensor_alpha;
        if (!g.peft_alpha.empty()) {
            tensor_alpha = read_alpha_checked(map, resolved_path, g.peft_alpha);
        } else if (g.has(KeyRole::alpha)) {
            tensor_alpha = read_alpha_checked(map, resolved_path, g.at(KeyRole::alpha));
        }
        const std::optional<double> cfg_alpha = config_alpha_for(cfg, stem);

        uint64_t params = 0;
        for (const std::string& tn : g.tensors) {
            if (!tn.empty()) params += static_cast<uint64_t>(map.require(tn).numel());
        }
        if (!g.peft_alpha.empty()) {
            params += static_cast<uint64_t>(map.require(g.peft_alpha).numel());
        }

        if (family_count == 1) {
            Entry e{};
            e.file_idx = file_idx;
            e.row_offset = g.target.row_offset;
            e.in_cols = lin.cols;
            e.swap_up_halves = g.target.swap_up_halves;
            e.strength = file.strength;
            if (has_lora) {
                parse_lora_entry(where, map, g, lin, tensor_alpha, cfg_alpha, meta_alpha,
                                 cfg.use_rslora, file.strength, e);
            } else if (has_kron) {
                parse_kron_entry(where, map, g, lin, tensor_alpha, file.strength, e);
            } else if (has_loha) {
                parse_loha_entry(where, map, g, lin, tensor_alpha, file.strength, e);
            } else {
                const safetensors::TensorInfo& vd = map.require(g.at(KeyRole::diff));
                check_2d_storage(where, g.at(KeyRole::diff), vd);
                if (vd.shape[1] != lin.cols) {
                    throw std::runtime_error(where + "diff cols mismatch");
                }
                check_out_rows(where, static_cast<int>(vd.shape[0]), lin, g.target.row_offset,
                               g.target.from_alias);
                e.kind = AdapterKind::diff;
                e.out_rows = static_cast<int>(vd.shape[0]);
                e.scale = file.strength;
                e.t0 = g.at(KeyRole::diff);
            }
            if (g.has(KeyRole::dora_scale)) {
                e.dora_name = g.at(KeyRole::dora_scale);
                validate_dora(where, map, e.dora_name, e.out_rows, lin.cols, e.dora_input_axis,
                              e.dora_elems);
            }
            out.entries.emplace_back(bare_target, std::move(e));
        }

        bool bias_matched = false;
        if (has_diff_b) {
            const std::string& bn = g.at(KeyRole::diff_b);
            const safetensors::TensorInfo& vb = map.require(bn);
            if (!lin.has_bias) {
                params -= static_cast<uint64_t>(vb.numel());
                record_skip(out.stats, bn, static_cast<uint64_t>(vb.numel()));
            } else {
                if (!vb.storage.has_value() || !is_adapter_storage(*vb.storage) ||
                    vb.shape.size() != 1 || vb.shape[0] < 1) {
                    throw std::runtime_error(where + "diff_b '" + bn + "' must be 1-D float/FP8");
                }
                check_out_rows(where, static_cast<int>(vb.shape[0]), lin, g.target.row_offset,
                               g.target.from_alias);
                if (g.target.swap_up_halves && (vb.shape[0] % 2 != 0)) {
                    throw std::runtime_error(where + "diff_b swap_up_halves requires even length");
                }
                out.bias_entries.emplace_back(
                    bare_target,
                    BiasEntry{file_idx, bn, g.target.row_offset, static_cast<int>(vb.shape[0]),
                              g.target.swap_up_halves, file.strength});
                bias_matched = true;
            }
        }
        if (family_count == 1 || bias_matched) {
            ++out.stats.matched_adapters;
            out.stats.matched_params += params;
        }
    }

    if (out.stats.matched_adapters == 0 && !claimed_by_policy) {
        throw std::runtime_error(
            ps + ": 0 adapter tensors matched the model (skipped " +
            std::to_string(out.stats.skipped_tensors) + " tensors" +
            (out.stats.skipped_samples.empty() ? ""
                                               : (", e.g. " + join_samples(out.stats.skipped_samples))) +
            "); check model architecture");
    }
    return out;
}

}  // namespace

std::string join_samples(const std::vector<std::string>& samples) {
    std::string out;
    for (std::size_t i = 0; i < samples.size(); ++i) {
        if (i > 0) out += ", ";
        out += samples[i];
    }
    return out;
}

std::unordered_map<std::string, const Linear*> build_linear_index(std::span<const Linear> linears) {
    std::unordered_map<std::string, const Linear*> by_key;
    by_key.reserve(linears.size() * 6);
    for (const Linear& lin : linears) {
        const std::string bare_str(strip_prefixes(lin.key));
        const std::string bare_stem(strip_weight_suffix(bare_str));
        const std::string under = dot_to_under(bare_stem);
        by_key.emplace(lin.key, &lin);
        by_key.emplace(bare_str, &lin);
        by_key.emplace(bare_stem, &lin);
        by_key.emplace("lora_unet_" + under, &lin);
        by_key.emplace("lycoris_" + under, &lin);
        by_key.emplace("lora_transformer_" + under, &lin);
    }
    return by_key;
}

ParsedAdapter parse_adapter_file(std::size_t file_idx, const File& file,
                                 const std::unordered_map<std::string, const Linear*>& by_key,
                                 const KeyPolicy& policy) {
    const std::filesystem::path resolved = resolve_adapter_path(file.path);
    if (checkpoint::is_gguf_file(resolved)) {
        return parse_gguf_file(file_idx, file, resolved, by_key, policy);
    }
    return parse_safetensors_file(file_idx, file, resolved, by_key, policy);
}

}  // namespace seppia::lora::detail
