#pragma once

#include "models/nemochonk/arch.h"

#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>

namespace seppia::models::nemochonk {

struct MappedKey {
    std::string canonical;
    bool is_scale = false;
    bool is_ignored = false;
    bool is_mtp = false;
    bool is_vision = false;
    int block_idx = -1;
    int expert_idx = -1;
};

bool is_ignored_safetensors_key(std::string_view key) noexcept;

bool is_bf16_excluded_from_mxfp8(std::string_view canonical_key, bool is_gdp_block = false,
                                 bool gdp_layer_lacks_gate_scales = true) noexcept;

std::optional<MappedKey> map_safetensors_key(std::string_view key, const Schedule& sched);

std::unordered_map<std::string, std::string> build_safetensors_key_map(
    const std::vector<std::string_view>& keys, const Schedule& sched);

std::string gguf_block_key(int block_idx, std::string_view suffix);

bool is_mtp_key(std::string_view key, int trunk_blocks = -1) noexcept;

bool is_vision_key(std::string_view key) noexcept;

}  // namespace seppia::models::nemochonk
