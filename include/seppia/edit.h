#pragma once

#include "seppia/edit_visit.h"
#include "seppia/model_config.h"
#include "seppia/types.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia::edit {

enum class Kind : uint8_t {
    none,
    ablation,
    steer,
    combined,
};

inline constexpr auto k_kind_names = seppia_to_array<std::pair<std::string_view, Kind>>({
    {"none", Kind::none},
    {"ablation", Kind::ablation},
    {"steer", Kind::steer},
    {"combined", Kind::combined},
});

constexpr std::string_view name_of(Kind kind) noexcept { return lookup_name(k_kind_names, kind); }

struct ControlVector {
    std::filesystem::path path;
    float scale = 1.0f;
};

struct Settings {
    std::optional<std::filesystem::path> ablation_path;
    std::optional<std::filesystem::path> steer_path;
    float steer_scale = 1.0f;
    std::vector<ControlVector> control_vectors;
    int control_layer_start = -1;
    int control_layer_end = -1;
};

struct Plan {
    Kind kind = Kind::none;
    uint64_t hash = 0;
    std::vector<Visit> attn;
    std::vector<Visit> mlp;
    std::unique_ptr<void, void (*)(void*)> device_owner{nullptr, +[](void*) {}};

    Plan() noexcept = default;
    ~Plan() = default;
    Plan(const Plan&) = delete;
    Plan& operator=(const Plan&) = delete;

    Plan(Plan&& other) noexcept
        : kind(std::exchange(other.kind, Kind::none)),
          hash(std::exchange(other.hash, 0)),
          attn(std::move(other.attn)),
          mlp(std::move(other.mlp)),
          device_owner(std::move(other.device_owner)) {}

    Plan& operator=(Plan&& other) noexcept {
        if (this != &other) {
            kind = std::exchange(other.kind, Kind::none);
            hash = std::exchange(other.hash, 0);
            attn = std::move(other.attn);
            mlp = std::move(other.mlp);
            device_owner = std::move(other.device_owner);
        }
        return *this;
    }

    bool is_active() const noexcept { return kind != Kind::none; }

    Visit attn_at(int visit) const noexcept {
        return visit >= 0 && static_cast<std::size_t>(visit) < attn.size()
                   ? attn[static_cast<std::size_t>(visit)]
                   : Visit{};
    }

    Visit mlp_at(int visit) const noexcept {
        return visit >= 0 && static_cast<std::size_t>(visit) < mlp.size()
                   ? mlp[static_cast<std::size_t>(visit)]
                   : Visit{};
    }
};

Plan load(const Settings& settings, Stream stream,
          const ModelConfig& cfg = ModelConfig::inkling2_mini());

}
