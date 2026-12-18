#pragma once

#include "seppia/engine.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia::image {

inline constexpr int k_tile_px = 40;
inline constexpr int k_max_tokens = 10609;

struct Limits {
    int max_tokens = 4096;
    int max_side_px = 16384;
    std::int64_t max_pixels = std::int64_t(1) << 26;
    int tile_px = k_tile_px;
    GridSpec grid{};
};

struct Error : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct Image {
    int width_px = 0;
    int height_px = 0;
    int source_width_px = 0;
    int source_height_px = 0;
    int tile_px = k_tile_px;
    GridSpec grid{};
    std::vector<std::uint8_t> rgb;
    std::uint64_t hash = 0;

    [[nodiscard]] GridDims dims() const noexcept {
        GridSpec g = grid;
        g.tile_px = tile_px;
        return g.dims(height_px, width_px);
    }
    [[nodiscard]] int rows() const noexcept { return dims().rows; }
    [[nodiscard]] int cols() const noexcept { return dims().cols; }
    [[nodiscard]] int tokens() const noexcept { return dims().tokens; }
};

[[nodiscard]] inline int tokens(int height_px, int width_px, int tile_px = k_tile_px) noexcept {
    if (height_px <= 0 || width_px <= 0) return 0;
    const int step = tile_px > 0 ? tile_px : k_tile_px;
    return ((height_px + step - 1) / step) * ((width_px + step - 1) / step);
}

[[nodiscard]] inline int tokens(int height_px, int width_px, const GridSpec& grid) noexcept {
    return grid.tokens(height_px, width_px);
}

[[nodiscard]] std::pair<int, int> fit(int height_px, int width_px, int max_tokens,
                                      int tile_px = k_tile_px);

[[nodiscard]] std::pair<int, int> fit(int height_px, int width_px, const GridSpec& grid);

[[nodiscard]] std::string decode_base64(std::string_view text);

[[nodiscard]] Image decode(std::span<const std::uint8_t> bytes, const Limits& limits = {});

[[nodiscard]] Image decode_data_uri(std::string_view uri, const Limits& limits = {});

[[nodiscard]] std::vector<std::uint8_t> reduce(std::span<const std::uint8_t> rgb, int height_px, int width_px,
                                               int out_height_px, int out_width_px);

[[nodiscard]] std::vector<float> resize_bicubic_opencv(std::span<const std::uint8_t> rgb, int height_px, int width_px,
                                                       int out_height_px, int out_width_px);

[[nodiscard]] std::uint64_t hash_pixels(int width_px, int height_px, std::span<const std::uint8_t> rgb) noexcept;

[[nodiscard]] std::int32_t token_id(std::uint64_t hash, int index) noexcept;

}  // namespace seppia::image
