#pragma once

#include "seppia/model_config.h"
#include "seppia/weights.h"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::weights {

struct LayerOverrides {
    std::vector<std::optional<DenseFormat>> dense;
    std::vector<std::optional<DenseFormat>> wproj;
    std::vector<std::optional<DenseFormat>> wo;
    std::optional<DenseFormat> head;
    std::optional<DenseFormat> embed;
    std::optional<std::filesystem::path> quant_override_dir;

    int num_layers() const noexcept { return static_cast<int>(dense.size()); }
};

struct Policy {
    std::vector<DenseFormat> wproj;
    std::vector<DenseFormat> wo;
    std::vector<ExpertFormat> w13_expert;
    std::vector<ExpertFormat> w2_expert;
    DenseFormat head = DenseFormat::bf16;
    DenseFormat embed = DenseFormat::bf16;
    bool is_embed_host = false;
    bool dense_fp8_repack = false;
    std::optional<std::filesystem::path> quant_override_dir;

    int num_layers() const noexcept { return static_cast<int>(wproj.size()); }
    bool operator==(const Policy&) const = default;
};

LayerOverrides parse_overrides(std::string_view spec,
                               const ModelConfig& cfg = ModelConfig::inkling2_mini());

Policy resolve(DenseFormat base_dense, bool is_embed_host, const LayerOverrides& overrides,
               const ModelConfig& cfg = ModelConfig::inkling2_mini());
std::string summarize(const Policy& policy);
uint64_t hash(const Policy& policy) noexcept;

}  // namespace seppia::weights
