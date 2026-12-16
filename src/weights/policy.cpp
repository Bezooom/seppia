#include "seppia/weights_policy.h"

#include "core/math.h"
#include "core/parse.h"

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

namespace seppia::weights {
namespace {

int parse_layer_index(std::string_view token, int num_layers, std::string_view full_entry) {
    if (token.empty()) {
        throw std::invalid_argument("weights::parse_overrides: empty layer index in '" +
                                    std::string(full_entry) + "'");
    }
    int value = -1;
    const auto [ptr, ec] = std::from_chars(token.data(), token.data() + token.size(), value);
    if (ec != std::errc{} || ptr != token.data() + token.size() || value < 0 ||
        value >= num_layers) {
        throw std::invalid_argument("weights::parse_overrides: layer index out of range in '" +
                                    std::string(full_entry) + "'");
    }
    return value;
}

std::pair<int, int> parse_layer_range(std::string_view range_sv, int num_layers,
                                      std::string_view full_entry) {
    if (range_sv.empty()) return {0, num_layers - 1};
    const std::size_t dash = range_sv.find('-');
    if (dash == std::string_view::npos) {
        const int idx = parse_layer_index(range_sv, num_layers, full_entry);
        return {idx, idx};
    }
    const int lo = parse_layer_index(range_sv.substr(0, dash), num_layers, full_entry);
    const int hi = parse_layer_index(range_sv.substr(dash + 1), num_layers, full_entry);
    if (lo > hi) {
        throw std::invalid_argument("weights::parse_overrides: inverted layer range in '" +
                                    std::string(full_entry) + "'");
    }
    return {lo, hi};
}

void append_runs(std::string& out, std::string_view prefix,
                 const std::vector<DenseFormat>& formats) {
    const int n = static_cast<int>(formats.size());
    int i = 0;
    while (i < n) {
        int j = i + 1;
        while (j < n &&
               formats[static_cast<std::size_t>(j)] == formats[static_cast<std::size_t>(i)]) {
            ++j;
        }
        if (!out.empty()) out.push_back(',');
        out.append(prefix);
        out.append(std::to_string(i));
        if (j - 1 > i) {
            out.push_back('-');
            out.append(std::to_string(j - 1));
        }
        out.push_back(':');
        out.append(name_of(formats[static_cast<std::size_t>(i)]));
        i = j;
    }
}

}  // namespace

LayerOverrides parse_overrides(std::string_view spec, const ModelConfig& cfg) {
    if (cfg.num_layers <= 0) {
        throw std::invalid_argument("weights::parse_overrides: num_layers must be positive");
    }
    const auto n = static_cast<std::size_t>(cfg.num_layers);
    LayerOverrides out{};
    out.dense.resize(n);
    out.wproj.resize(n);
    out.wo.resize(n);
    spec = parse::trim_ascii(spec);
    if (spec.empty()) return out;

    for (const std::string_view raw_entry : parse::split(spec, ',')) {
        const std::string_view entry = parse::trim_ascii(raw_entry);
        if (entry.empty()) {
            throw std::invalid_argument("weights::parse_overrides: empty entry in '" +
                                        std::string(spec) + "'");
        }
        const std::size_t colon = entry.find(':');
        if (colon == std::string_view::npos || colon == 0 || colon + 1 >= entry.size()) {
            throw std::invalid_argument("weights::parse_overrides: expected target:format in '" +
                                        std::string(entry) + "'");
        }
        const std::string target = parse::ascii_lower(parse::trim_ascii(entry.substr(0, colon)));
        const std::string fmt_str = parse::ascii_lower(parse::trim_ascii(entry.substr(colon + 1)));
        const auto fmt = parse_dense(fmt_str);
        if (!fmt) {
            throw std::invalid_argument("weights::parse_overrides: unknown dense format '" +
                                        fmt_str + "'");
        }

        if (target == "all") {
            std::fill(out.dense.begin(), out.dense.end(), *fmt);
            out.head = *fmt;
        } else if (target == "head") {
            out.head = *fmt;
        } else if (target == "embed") {
            out.embed = *fmt;
        } else if (target.starts_with("wproj")) {
            const auto [lo, hi] =
                parse_layer_range(std::string_view(target).substr(5), cfg.num_layers, entry);
            for (int i = lo; i <= hi; ++i) out.wproj[static_cast<std::size_t>(i)] = *fmt;
        } else if (target.starts_with("wo")) {
            const auto [lo, hi] =
                parse_layer_range(std::string_view(target).substr(2), cfg.num_layers, entry);
            for (int i = lo; i <= hi; ++i) out.wo[static_cast<std::size_t>(i)] = *fmt;
        } else if (target.size() >= 2 && target[0] == 'l') {
            const auto [lo, hi] =
                parse_layer_range(std::string_view(target).substr(1), cfg.num_layers, entry);
            for (int i = lo; i <= hi; ++i) out.dense[static_cast<std::size_t>(i)] = *fmt;
        } else {
            throw std::invalid_argument("weights::parse_overrides: unknown target '" + target +
                                        "'");
        }

    }
    return out;
}

Policy resolve(DenseFormat base_dense, bool is_embed_host, const LayerOverrides& overrides,
               const ModelConfig& cfg) {
    const auto n = static_cast<std::size_t>(cfg.num_layers > 0 ? cfg.num_layers : 0);
    Policy policy{};
    policy.wproj.resize(n);
    policy.wo.resize(n);
    policy.w13_expert.resize(n);
    policy.w2_expert.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        const DenseFormat layer_dense =
            (i < overrides.dense.size() && overrides.dense[i]) ? *overrides.dense[i] : base_dense;
        policy.wproj[i] =
            (i < overrides.wproj.size() && overrides.wproj[i]) ? *overrides.wproj[i] : layer_dense;
        policy.wo[i] =
            (i < overrides.wo.size() && overrides.wo[i]) ? *overrides.wo[i] : layer_dense;
        policy.w13_expert[i] = ExpertFormat::nvfp4;
        policy.w2_expert[i] = ExpertFormat::nvfp4;
    }
    policy.head = overrides.head.value_or(base_dense);
    policy.embed = overrides.embed.value_or(DenseFormat::bf16);
    policy.is_embed_host = is_embed_host;
    policy.quant_override_dir = overrides.quant_override_dir;
    return policy;
}

std::string summarize(const Policy& policy) {
    if (policy.wproj.empty()) return std::string(name_of(policy.head));
    const DenseFormat first = policy.wproj[0];
    bool all_same_proj = true;
    bool wproj_equals_wo = (policy.wproj.size() == policy.wo.size());
    for (std::size_t i = 0; i < policy.wproj.size(); ++i) {
        if (i >= policy.wo.size() || policy.wproj[i] != policy.wo[i]) wproj_equals_wo = false;
        if (policy.wproj[i] != first || (i < policy.wo.size() && policy.wo[i] != first)) {
            all_same_proj = false;
        }
    }

    if (all_same_proj && policy.head == first && policy.embed == DenseFormat::bf16) {
        std::string out(name_of(first));
        if (policy.dense_fp8_repack) out.append(",dense_fp8_repack");
        return out;
    }

    std::string out;
    if (wproj_equals_wo) {
        append_runs(out, "L", policy.wproj);
    } else {
        append_runs(out, "wproj", policy.wproj);
        append_runs(out, "wo", policy.wo);
    }
    if (!out.empty()) out.push_back(',');
    out.append("head:");
    out.append(name_of(policy.head));
    if (policy.embed != DenseFormat::bf16) {
        out.append(",embed:");
        out.append(name_of(policy.embed));
    }
    if (policy.dense_fp8_repack) out.append(",dense_fp8_repack");
    return out;
}

uint64_t hash(const Policy& policy) noexcept {
    uint64_t h = math::k_fnv1a64_offset;
    auto mix = [&](const void* data, std::size_t n) noexcept { h = math::fnv1a64(data, n, h); };
    auto mix_byte = [&](uint8_t b) noexcept { mix(&b, 1); };
    for (DenseFormat f : policy.wproj) mix_byte(static_cast<uint8_t>(f));
    for (DenseFormat f : policy.wo) mix_byte(static_cast<uint8_t>(f));
    for (ExpertFormat f : policy.w13_expert) mix_byte(static_cast<uint8_t>(f));
    for (ExpertFormat f : policy.w2_expert) mix_byte(static_cast<uint8_t>(f));
    mix_byte(static_cast<uint8_t>(policy.head));
    mix_byte(static_cast<uint8_t>(policy.embed));
    mix_byte(static_cast<uint8_t>(policy.dense_fp8_repack ? 1 : 0));
    mix_byte(static_cast<uint8_t>(policy.quant_override_dir.has_value() ? 1 : 0));
    if (policy.quant_override_dir) {
        const auto& native = policy.quant_override_dir->native();
        mix(native.data(), native.size() * sizeof(std::filesystem::path::value_type));
    }
    return math::splitmix64(h);
}

}  // namespace seppia::weights
