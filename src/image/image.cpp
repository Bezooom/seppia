#include "image/image.h"

#include "core/math.h"
#include "core/parse.h"

#include <stb/stb_image.h>
#include <webp/decode.h>
#include <webp/demux.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>

namespace seppia::image {
namespace {

constexpr std::uint8_t k_hash_version = 1;
constexpr std::uint64_t k_hash_gamma = 0x9E3779B97F4A7C15ull;

struct DecodedRaw {
    int width_px = 0;
    int height_px = 0;
    int channels = 0;
    std::unique_ptr<std::uint8_t, void (*)(void*)> pixels{nullptr, +[](void*) {}};
};

void check_dimensions(int width_px, int height_px, const Limits& limits) {
    if (width_px < 1 || height_px < 1) throw Error("image has no pixels");
    if (width_px > limits.max_side_px || height_px > limits.max_side_px ||
        std::int64_t(width_px) * height_px > limits.max_pixels) {
        throw Error("image of " + std::to_string(width_px) + "x" + std::to_string(height_px) +
                    " pixels is too large (at most " + std::to_string(limits.max_side_px) + " per side and " +
                    std::to_string(limits.max_pixels) + " in all)");
    }
}

bool is_webp(std::span<const std::uint8_t> bytes) noexcept {
    return bytes.size() >= 12 && std::memcmp(bytes.data(), "RIFF", 4) == 0 &&
           std::memcmp(bytes.data() + 8, "WEBP", 4) == 0;
}

DecodedRaw decode_webp(std::span<const std::uint8_t> bytes, const Limits& limits) {
    WebPBitstreamFeatures features;
    if (WebPGetFeatures(bytes.data(), bytes.size(), &features) != VP8_STATUS_OK) {
        throw Error("image is not a valid WebP file");
    }
    check_dimensions(features.width, features.height, limits);
    DecodedRaw raw;
    raw.width_px = features.width;
    raw.height_px = features.height;
    raw.channels = features.has_alpha ? 4 : 3;
    if (features.has_animation) {
        WebPAnimDecoderOptions options;
        if (!WebPAnimDecoderOptionsInit(&options)) throw Error("WebP image could not be decoded");
        options.color_mode = MODE_RGBA;
        options.use_threads = 0;
        const WebPData data{bytes.data(), bytes.size()};
        const std::unique_ptr<WebPAnimDecoder, void (*)(WebPAnimDecoder*)> decoder(
            WebPAnimDecoderNew(&data, &options), &WebPAnimDecoderDelete);
        std::uint8_t* canvas = nullptr;
        int timestamp = 0;
        if (!decoder || !WebPAnimDecoderGetNext(decoder.get(), &canvas, &timestamp)) {
            throw Error("WebP image could not be decoded");
        }
        const std::size_t pixel_count = std::size_t(raw.width_px) * raw.height_px;
        auto* copy = static_cast<std::uint8_t*>(std::malloc(pixel_count * std::size_t(raw.channels)));
        if (!copy) throw Error("image is too large");
        if (raw.channels == 4) {
            std::memcpy(copy, canvas, pixel_count * 4);
        } else {
            for (std::size_t i = 0; i < pixel_count; ++i) {
                copy[i * 3 + 0] = canvas[i * 4 + 0];
                copy[i * 3 + 1] = canvas[i * 4 + 1];
                copy[i * 3 + 2] = canvas[i * 4 + 2];
            }
        }
        raw.pixels = {copy, &std::free};
    } else {
        int width_px = 0;
        int height_px = 0;
        std::uint8_t* pixels = features.has_alpha ? WebPDecodeRGBA(bytes.data(), bytes.size(), &width_px, &height_px)
                                                  : WebPDecodeRGB(bytes.data(), bytes.size(), &width_px, &height_px);
        if (!pixels) throw Error("WebP image could not be decoded");
        raw.pixels = {pixels, &WebPFree};
        if (width_px != raw.width_px || height_px != raw.height_px) throw Error("WebP image could not be decoded");
    }
    return raw;
}

DecodedRaw decode_stb(std::span<const std::uint8_t> bytes, const Limits& limits) {
    const int length = int(bytes.size());
    DecodedRaw raw;
    if (!stbi_info_from_memory(bytes.data(), length, &raw.width_px, &raw.height_px, &raw.channels)) {
        throw Error("image is not a supported PNG, JPEG, WebP, GIF or BMP file");
    }
    check_dimensions(raw.width_px, raw.height_px, limits);
    stbi_uc* pixels = stbi_load_from_memory(bytes.data(), length, &raw.width_px, &raw.height_px, &raw.channels, 0);
    if (!pixels) {
        const char* reason = stbi_failure_reason();
        throw Error(std::string("image could not be decoded") + (reason ? std::string(": ") + reason : std::string()));
    }
    raw.pixels = {pixels, +[](void* p) { stbi_image_free(p); }};
    if (raw.channels < 1 || raw.channels > 4) throw Error("image has an unsupported number of channels");
    return raw;
}

void composite_to_rgb(const DecodedRaw& raw, std::vector<std::uint8_t>& rgb, AlphaBg alpha_bg) {
    const int width_px = raw.width_px;
    const int height_px = raw.height_px;
    const std::uint8_t* src = raw.pixels.get();
    std::uint8_t* dst = rgb.data();
    const bool white_bg = (alpha_bg == AlphaBg::white);

    if (raw.channels == 3) {
        std::memcpy(dst, src, rgb.size());
        return;
    }
    if (raw.channels == 1) {
        const std::size_t pixel_count = std::size_t(width_px) * height_px;
        for (std::size_t i = 0; i < pixel_count; ++i, dst += 3) {
            const std::uint8_t g = src[i];
            dst[0] = g;
            dst[1] = g;
            dst[2] = g;
        }
        return;
    }
    if (raw.channels == 2) {
        for (int y = 0; y < height_px; ++y) {
            const int y_tile = y >> 3;
            for (int x = 0; x < width_px; ++x, src += 2, dst += 3) {
                const int a = src[1];
                const int bg = white_bg ? 255 : (((y_tile + (x >> 3)) & 1) == 0 ? 204 : 153);
                const auto v = std::uint8_t((int(src[0]) * a + bg * (255 - a) + 127) / 255);
                dst[0] = v;
                dst[1] = v;
                dst[2] = v;
            }
        }
        return;
    }
    for (int y = 0; y < height_px; ++y) {
        const int y_tile = y >> 3;
        for (int x = 0; x < width_px; ++x, src += 4, dst += 3) {
            const int a = src[3];
            const int bg = white_bg ? 255 : (((y_tile + (x >> 3)) & 1) == 0 ? 204 : 153);
            const int bg_term = bg * (255 - a) + 127;
            dst[0] = std::uint8_t((int(src[0]) * a + bg_term) / 255);
            dst[1] = std::uint8_t((int(src[1]) * a + bg_term) / 255);
            dst[2] = std::uint8_t((int(src[2]) * a + bg_term) / 255);
        }
    }
}

}  // namespace

std::pair<int, int> fit(int height_px, int width_px, int max_tokens, int tile_px) {
    GridSpec g{};
    g.tile_px = tile_px > 0 ? tile_px : k_tile_px;
    g.max_tokens = max_tokens;
    return fit(height_px, width_px, g);
}

std::pair<int, int> fit(int height_px, int width_px, const GridSpec& grid) {
    const int step = grid.tile_px > 0 ? grid.tile_px : k_tile_px;
    const int max_tokens = std::max(1, grid.max_tokens);
    GridSpec eff = grid;
    eff.tile_px = step;
    if (eff.tokens(height_px, width_px) <= max_tokens) return {height_px, width_px};
    const int usable = std::max(1, max_tokens - eff.image_extra_tokens);
    const double scale =
        std::sqrt(double(usable) * step * step / (double(height_px) * double(width_px)));
    const bool wide = width_px >= height_px;
    int longer = std::max(1, int(std::floor((wide ? width_px : height_px) * scale)));
    const double ratio = double(wide ? height_px : width_px) / double(wide ? width_px : height_px);
    for (;; --longer) {
        const int shorter = std::max(1, int(std::lround(longer * ratio)));
        const int h = wide ? shorter : longer;
        const int w = wide ? longer : shorter;
        if (eff.tokens(h, w) <= max_tokens || longer == 1) return {h, w};
    }
}

std::string decode_base64(std::string_view text) {
    static constexpr auto k_table = [] {
        std::array<std::int8_t, 256> t{};
        t.fill(-1);
        constexpr std::string_view k_alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for (int i = 0; i < 64; ++i) t[static_cast<unsigned char>(k_alphabet[std::size_t(i)])] = std::int8_t(i);
        return t;
    }();
    std::string out;
    out.reserve(text.size() / 4 * 3 + 3);
    std::uint32_t buffer = 0;
    int bits = 0;
    std::size_t symbols = 0;
    bool padded = false;
    for (const char ch : text) {
        const auto c = static_cast<unsigned char>(ch);
        if (c == ' ' || c == '\n' || c == '\r' || c == '\t') continue;
        if (c == '=') {
            padded = true;
            continue;
        }
        const int v = k_table[c];
        if (v < 0 || padded) throw Error("image data is not valid base64");
        buffer = (buffer << 6) | std::uint32_t(v);
        bits += 6;
        ++symbols;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(char((buffer >> bits) & 0xFF));
        }
    }
    if (symbols % 4 == 1) throw Error("image data is not valid base64");
    return out;
}

std::uint64_t hash_pixels(int width_px, int height_px, std::span<const std::uint8_t> rgb) noexcept {
    std::uint64_t h =
        math::fmix64((std::uint64_t(std::uint32_t(width_px)) << 32) | std::uint32_t(height_px)) ^ k_hash_version;
    const std::uint8_t* p = rgb.data();
    std::size_t n = rgb.size();
    for (; n >= 8; p += 8, n -= 8) {
        std::uint64_t word = 0;
        std::memcpy(&word, p, 8);
        h = math::fmix64(h + k_hash_gamma + word);
    }
    if (n > 0) {
        std::uint64_t word = 0;
        std::memcpy(&word, p, n);
        h = math::fmix64(h + k_hash_gamma + word);
    }
    return math::fmix64(h ^ std::uint64_t(rgb.size()));
}

std::int32_t token_id(std::uint64_t hash, int index) noexcept {
    const std::uint64_t v = math::fmix64(hash ^ (std::uint64_t(std::uint32_t(index)) + 1) * k_hash_gamma) >> 33;
    return std::int32_t(-1 - std::int64_t(v));
}

Image decode(std::span<const std::uint8_t> bytes, const Limits& limits) {
    if (bytes.empty()) throw Error("image is empty");
    if (bytes.size() > std::size_t(0x7FFFFFFF)) throw Error("image is too large");
    DecodedRaw raw = is_webp(bytes) ? decode_webp(bytes, limits) : decode_stb(bytes, limits);
    const int width_px = raw.width_px;
    const int height_px = raw.height_px;

    Image image;
    image.source_width_px = width_px;
    image.source_height_px = height_px;
    std::vector<std::uint8_t> rgb(std::size_t(width_px) * height_px * 3);
    composite_to_rgb(raw, rgb, limits.grid.alpha_bg);
    raw.pixels.reset();

    GridSpec eff = limits.grid;
    eff.tile_px = limits.tile_px > 0 ? limits.tile_px : (eff.tile_px > 0 ? eff.tile_px : k_tile_px);
    const int cap = std::clamp(limits.max_tokens, 1, k_max_tokens);
    eff.max_tokens = eff.max_tokens > 0 ? std::min(eff.max_tokens, cap) : cap;
    int out_height_px = height_px;
    int out_width_px = width_px;
    if (eff.resize_policy == ResizePolicy::max_side_deferred_f32) {
        if (eff.tokens(height_px, width_px) > eff.max_tokens) {
            throw Error("image exceeds maximum token limit");
        }
    } else {
        std::tie(out_height_px, out_width_px) = fit(height_px, width_px, eff);
        if (out_height_px != height_px || out_width_px != width_px) {
            rgb = reduce(rgb, height_px, width_px, out_height_px, out_width_px);
        }
    }
    image.width_px = out_width_px;
    image.height_px = out_height_px;
    image.tile_px = eff.tile_px;
    image.grid = eff;
    image.rgb = std::move(rgb);
    image.hash = hash_pixels(image.width_px, image.height_px, image.rgb);
    return image;
}

Image decode_data_uri(std::string_view uri, const Limits& limits) {
    if (!parse::starts_with_icase(uri, "data:")) throw Error("only data: URIs are supported for images");
    const std::size_t comma = uri.find(',');
    if (comma == std::string_view::npos) throw Error("image data: URI has no data");
    const std::string_view header = uri.substr(5, comma - 5);
    constexpr std::string_view k_marker = ";base64";
    if (header.size() < k_marker.size() || !parse::starts_with_icase(header.substr(header.size() - k_marker.size()), k_marker)) {
        throw Error("image data: URI must be base64-encoded (data:image/png;base64,...)");
    }
    const std::string bytes = decode_base64(uri.substr(comma + 1));
    return decode(std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()),
                  limits);
}

}  // namespace seppia::image
