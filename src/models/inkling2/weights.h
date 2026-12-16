#pragma once

#include "core/heap.h"
#include "core/memory.h"
#include "kernels/moe/moe.h"
#include "models/inkling2/arch.h"
#include "seppia/types.h"
#include "seppia/weights.h"
#include "seppia/weights_policy.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <utility>

namespace seppia::models::inkling2 {

struct Layer {
    int idx = 0;
    bool full = false;
    bool loop = false;

    const float* attn_norm3 = nullptr;
    const float* mlp_norm = nullptr;

    weights::Dense wproj{};
    weights::Dense wo{};

    const float* q_scale = nullptr;
    const float* r_scale = nullptr;
    const float* rel_proj = nullptr;
    const float* k_static = nullptr;
    const float* v_static = nullptr;
    const float* k_conv = nullptr;
    const float* v_conv = nullptr;
    const float* attn_conv = nullptr;
    const float* mlp_conv = nullptr;
    const float* router_bias = nullptr;
    const uint16_t* router_bf16 = nullptr;
    const float* attn_query = nullptr;
    int attn_query_count = 0;
    const float* mlp_query = nullptr;

    weights::Dense qkv_gate_down{};
    weights::Dense qkv_gate_forget{};
    weights::Dense qkv_gate_gain{};
    weights::Dense mlp1_gate_down{};
    weights::Dense mlp1_gate_forget{};
    weights::Dense mlp1_gate_gain{};

    weights::Expert experts{};
    kernels::moe::ExpertLora experts_lora{};
};

struct Weights {
    std::array<Layer, k_layers> layers{};
    weights::Dense embed{};
    const float* embed_norm = nullptr;
    const float* final_query = nullptr;
    const float* final_norm = nullptr;
    weights::Dense unembed{};
    const float* message_queries = nullptr;
    weights::Policy resolved_policy{};
    weights::Container container = weights::Container::safetensors;
    uint64_t model_hash = 0;
    cuda::Heap heap;
    cuda::MappedHost embed_host;
};

std::unique_ptr<Weights> load_weights(
    const std::filesystem::path& model_path, const weights::Policy& policy, Stream stream,
    std::span<const std::pair<std::filesystem::path, float>> loras = {},
    std::span<const std::filesystem::path> extra_weights = {}, bool verify_pack = false);

}
