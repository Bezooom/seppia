#include "models/inkling2/gguf_load.h"

#include "core/check.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <string>

namespace seppia::models::inkling2 {
namespace {

using seppia::model::TensorRole;
using seppia::model::gguf_name;
using seppia::model::gguf_scale_name;
using seppia::model::safetensors_name;

std::string tensor_name(const checkpoint::Bundle& bundle, TensorRole role, int layer) {
    return bundle.container() == weights::Container::gguf ? gguf_name(role, layer)
                                                          : safetensors_name(role, layer);
}

bool is_gguf_conv_shape(std::span<const int64_t> shape, int channels) noexcept {
    if (shape.size() == 2) return shape[0] == k_conv_k && shape[1] == channels;
    if (shape.size() == 3) return shape[0] == k_conv_k && shape[1] == 1 && shape[2] == channels;
    return false;
}

std::string describe_dims(std::span<const int64_t> shape) {
    std::string out = "[";
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) out += ", ";
        out += std::to_string(shape[i]);
    }
    out.push_back(']');
    return out;
}

}  // namespace

const checkpoint::TensorInfo* find_tensor(const checkpoint::Bundle& bundle, TensorRole role,
                                          int layer) {
    return bundle.find(tensor_name(bundle, role, layer));
}

const checkpoint::TensorInfo& require_tensor(const checkpoint::Bundle& bundle, TensorRole role,
                                             int layer) {
    return bundle.require(tensor_name(bundle, role, layer));
}

std::vector<float> read_rel_proj_f32(const checkpoint::Bundle& bundle, int layer) {
    const checkpoint::TensorInfo& t = require_tensor(bundle, TensorRole::attn_rel_proj, layer);
    const bool is_gguf = t.source_container == weights::Container::gguf;
    if (is_gguf) {
        SEPPIA_CHECK(t.shape.size() == 2 && t.shape[0] == k_d_rel && t.shape[1] == k_rel_extent,
                     "inkling2 gguf: unexpected shape " + describe_dims(t.shape) + " for " +
                         t.name + " (expected [" + std::to_string(k_d_rel) + ", " +
                         std::to_string(k_rel_extent) + "])");
    }
    const std::vector<float> vals = bundle.read_f32(t.name);
    const std::size_t expected = static_cast<std::size_t>(k_d_rel) * k_rel_extent;
    SEPPIA_CHECK(vals.size() == expected,
                 "inkling2 load: attn_rel_proj numel mismatch for " + t.name);
    if (!is_gguf) return vals;

    std::vector<float> out(expected);
    for (int d = 0; d < k_rel_extent; ++d) {
        const auto du = static_cast<std::size_t>(d);
        for (int c = 0; c < k_d_rel; ++c) {
            const auto cu = static_cast<std::size_t>(c);
            out[cu * static_cast<std::size_t>(k_rel_extent) + du] =
                vals[du * static_cast<std::size_t>(k_d_rel) + cu];
        }
    }
    return out;
}

std::vector<float> read_sconv_static_f32(const checkpoint::Bundle& bundle, TensorRole role,
                                         int layer) {
    SEPPIA_CHECK((role == TensorRole::attn_k_sconv_static ||
                  role == TensorRole::attn_v_sconv_static) &&
                     is_full_layer(layer),
                 "inkling2 load: read_sconv_static_f32 expects full-layer k/v static role");
    const checkpoint::TensorInfo& t = require_tensor(bundle, role, layer);
    const bool is_gguf = t.source_container == weights::Container::gguf;
    if (is_gguf) {
        SEPPIA_CHECK(is_gguf_conv_shape(t.shape, k_kv_dim),
                     "inkling2 gguf: unexpected shape " + describe_dims(t.shape) +
                         " for full-layer conv " + t.name);
    }
    const std::vector<float> vals = bundle.read_f32(t.name);
    const std::size_t expected = static_cast<std::size_t>(k_conv_k) * k_kv_dim;
    SEPPIA_CHECK(vals.size() == expected,
                 "inkling2 load: sconv static numel mismatch for " + t.name);
    if (!is_gguf) return vals;

    std::vector<float> out(expected);
    for (int lag = 0; lag < k_conv_k; ++lag) {
        const auto lu = static_cast<std::size_t>(lag);
        const auto src_k = static_cast<std::size_t>(k_conv_k - 1 - lag);
        for (int c = 0; c < k_kv_dim; ++c) {
            const auto cu = static_cast<std::size_t>(c);
            out[lu * static_cast<std::size_t>(k_kv_dim) + cu] =
                vals[cu * static_cast<std::size_t>(k_conv_k) + src_k];
        }
    }
    return out;
}

std::vector<float> read_sconv_weight_f32(const checkpoint::Bundle& bundle, TensorRole role,
                                         int layer, int expected_channels) {
    SEPPIA_CHECK(expected_channels > 0, "inkling2 load: expected_channels must be positive");
    const checkpoint::TensorInfo& t = require_tensor(bundle, role, layer);
    if (t.source_container == weights::Container::gguf) {
        SEPPIA_CHECK(is_gguf_conv_shape(t.shape, expected_channels),
                     "inkling2 gguf: unexpected conv shape " + describe_dims(t.shape) + " for " +
                         t.name);
    }
    const std::vector<float> vals = bundle.read_f32(t.name);
    const std::size_t expected = static_cast<std::size_t>(expected_channels) * k_conv_k;
    SEPPIA_CHECK(vals.size() == expected, "inkling2 load: conv numel mismatch for " + t.name);
    return vals;
}

std::vector<float> read_message_queries_f32(const checkpoint::Bundle& bundle) {
    constexpr std::size_t k_loop_layers = static_cast<std::size_t>(k_loop_end - k_loop_start);
    constexpr std::size_t k_row = static_cast<std::size_t>(k_hidden);
    std::vector<float> mq(k_loop_layers * 4u * k_row);

    if (bundle.container() == weights::Container::gguf) {
        for (std::size_t i = 0; i < k_loop_layers; ++i) {
            const int layer = k_loop_start + static_cast<int>(i);
            const checkpoint::TensorInfo& t =
                require_tensor(bundle, TensorRole::loop_msg_query, layer);
            SEPPIA_CHECK(t.shape.size() == 2 && t.shape[0] == k_hidden && t.shape[1] == 4,
                         "inkling2 gguf: unexpected shape " + describe_dims(t.shape) + " for " +
                             t.name);
            const std::vector<float> vals = bundle.read_f32(t.name);
            SEPPIA_CHECK(vals.size() == 4u * k_row,
                         "inkling2 gguf: loop_msg_query numel mismatch for " + t.name);
            std::copy(vals.begin(), vals.end(),
                      mq.begin() + static_cast<std::ptrdiff_t>(i * 4u * k_row));
        }
        return mq;
    }

    const std::vector<float> queries =
        bundle.read_f32(require_tensor(bundle, TensorRole::loop_cross_pass_queries).name);
    const std::vector<float> kv_queries =
        bundle.read_f32(require_tensor(bundle, TensorRole::loop_cross_pass_kv_queries).name);
    const std::size_t expected = k_loop_layers * 2u * k_row;
    SEPPIA_CHECK(queries.size() == expected && kv_queries.size() == expected,
                 "weights: cross-pass message queries shape mismatch");
    for (std::size_t i = 0; i < k_loop_layers; ++i) {
        const float* rows[4] = {
            &queries[(2u * i) * k_row],
            &kv_queries[(2u * i) * k_row],
            &kv_queries[(2u * i + 1u) * k_row],
            &queries[(2u * i + 1u) * k_row],
        };
        for (std::size_t j = 0; j < 4u; ++j) {
            std::copy(rows[j], rows[j] + k_row,
                      mq.begin() + static_cast<std::ptrdiff_t>((i * 4u + j) * k_row));
        }
    }
    return mq;
}

std::vector<float> read_gguf_nvfp4_factors_f32(const checkpoint::Bundle& bundle,
                                               std::string_view tensor_name, int num_experts) {
    SEPPIA_CHECK(num_experts > 0, "inkling2 gguf: num_experts must be positive");
    const std::string scale_name = gguf_scale_name(tensor_name);
    if (!bundle.contains(scale_name)) {
        throw std::runtime_error("inkling2 gguf: missing NVFP4 scale tensor '" + scale_name +
                                 "' for '" + std::string(tensor_name) + "'");
    }

    const std::vector<float> raw = bundle.read_f32(scale_name);
    const auto experts_u = static_cast<std::size_t>(num_experts);
    if (raw.size() != 1u && raw.size() != experts_u) {
        throw std::runtime_error("inkling2 gguf: NVFP4 scale tensor '" + scale_name +
                                 "' has length " + std::to_string(raw.size()) + " (expected 1 or " +
                                 std::to_string(num_experts) + ")");
    }
    for (float v : raw) {
        if (!std::isfinite(v) || v < 0.0f) {
            throw std::runtime_error("inkling2 gguf: NVFP4 scale tensor '" + scale_name +
                                     "' contains non-finite or negative scale");
        }
    }
    if (raw.size() == 1u) return std::vector<float>(experts_u, raw[0]);
    return raw;
}

}  // namespace seppia::models::inkling2
