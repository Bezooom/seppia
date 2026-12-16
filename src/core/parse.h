#pragma once

#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace seppia::parse {

[[noreturn]] inline void fail(std::string_view key, std::string_view value, std::string_view why) {
    std::string msg(key);
    msg += '=';
    msg += value;
    msg += ": ";
    msg += why;
    throw std::invalid_argument(std::move(msg));
}

inline std::string ascii_lower(std::string_view text) {
    std::string out(text);
    for (char& ch : out) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return out;
}

inline std::string ascii_upper(std::string_view text) {
    std::string out(text);
    for (char& ch : out) {
        ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
    }
    return out;
}

inline bool starts_with_icase(std::string_view text, std::string_view prefix) noexcept {
    if (text.size() < prefix.size()) return false;
    for (std::size_t i = 0; i < prefix.size(); ++i) {
        const auto a = static_cast<unsigned char>(text[i]);
        const auto b = static_cast<unsigned char>(prefix[i]);
        if (std::tolower(a) != std::tolower(b)) return false;
    }
    return true;
}

inline bool ends_with_icase(std::string_view text, std::string_view suffix) noexcept {
    if (text.size() < suffix.size()) return false;
    const std::size_t offset = text.size() - suffix.size();
    for (std::size_t i = 0; i < suffix.size(); ++i) {
        const auto a = static_cast<unsigned char>(text[offset + i]);
        const auto b = static_cast<unsigned char>(suffix[i]);
        if (std::tolower(a) != std::tolower(b)) return false;
    }
    return true;
}

inline bool iequals_ascii(std::string_view a, std::string_view b) noexcept {
    return a.size() == b.size() && starts_with_icase(a, b);
}

struct NumberedShard {
    std::string prefix;
    uint32_t index = 0;
    uint32_t total = 0;
    uint32_t width = 5;
};

inline std::optional<NumberedShard> numbered_shard(std::string_view filename,
                                                   std::string_view expected_suffix) noexcept {
    if (expected_suffix.empty() || filename.size() <= expected_suffix.size()) return std::nullopt;
    if (!ends_with_icase(filename, expected_suffix)) return std::nullopt;

    const std::string_view stem = filename.substr(0, filename.size() - expected_suffix.size());
    const std::size_t of_pos = stem.rfind("-of-");
    if (of_pos == std::string_view::npos || of_pos < 2) return std::nullopt;

    const std::string_view total_sv = stem.substr(of_pos + 4);
    if (total_sv.empty() || total_sv.size() > 5) return std::nullopt;
    uint32_t total = 0;
    for (const char ch : total_sv) {
        if (ch < '0' || ch > '9') return std::nullopt;
        total = total * 10u + static_cast<uint32_t>(ch - '0');
    }
    if (total == 0) return std::nullopt;

    const std::size_t width = total_sv.size();
    if (of_pos < width + 2 || stem[of_pos - width - 1] != '-') return std::nullopt;
    const std::string_view idx_sv = stem.substr(of_pos - width, width);
    uint32_t index = 0;
    for (const char ch : idx_sv) {
        if (ch < '0' || ch > '9') return std::nullopt;
        index = index * 10u + static_cast<uint32_t>(ch - '0');
    }
    if (index == 0 || index > total) return std::nullopt;

    const std::string_view prefix_sv = stem.substr(0, of_pos - width - 1);
    if (prefix_sv.empty()) return std::nullopt;
    try {
        return NumberedShard{
            .prefix = std::string(prefix_sv),
            .index = index,
            .total = total,
            .width = static_cast<uint32_t>(width),
        };
    } catch (...) {
        return std::nullopt;
    }
}

inline std::string format_numbered_shard(const NumberedShard& shard, uint32_t index_1based,
                                         std::string_view suffix) {
    auto pad = [](uint32_t v, uint32_t w) {
        std::string s = std::to_string(v);
        if (s.size() < w) s.insert(0, w - s.size(), '0');
        return s;
    };
    return shard.prefix + "-" + pad(index_1based, shard.width) + "-of-" +
           pad(shard.total, shard.width) + std::string(suffix);
}

inline std::vector<std::string_view> split(std::string_view text, char delim = ',') {
    std::vector<std::string_view> out;
    std::size_t pos = 0;
    while (pos <= text.size()) {
        const std::size_t sep = text.find(delim, pos);
        out.push_back(sep == std::string_view::npos ? text.substr(pos) : text.substr(pos, sep - pos));
        if (sep == std::string_view::npos) break;
        pos = sep + 1;
    }
    return out;
}

inline std::string_view trim_ascii(std::string_view text) noexcept {
    while (!text.empty() && std::isspace(static_cast<unsigned char>(text.front()))) {
        text.remove_prefix(1);
    }
    while (!text.empty() && std::isspace(static_cast<unsigned char>(text.back()))) {
        text.remove_suffix(1);
    }
    return text;
}

template <class T>
T number(std::string_view key, std::string_view value, std::string_view text) {
    const std::string_view trimmed = trim_ascii(text);
    if (trimmed.empty()) fail(key, value, "empty number");
    if constexpr (std::is_integral_v<T>) {
        T parsed{};
        const char* end = trimmed.data() + trimmed.size();
        const auto [stop, err] = std::from_chars(trimmed.data(), end, parsed);
        if (err != std::errc{} || stop != end) {
            fail(key, value, "'" + std::string(trimmed) + "' is not a whole number");
        }
        return parsed;
    } else {
        const std::string buf(trimmed);
        char* end = nullptr;
        const double parsed = std::strtod(buf.c_str(), &end);
        if (end != buf.c_str() + buf.size() || !std::isfinite(parsed)) {
            fail(key, value, "'" + std::string(trimmed) + "' is not a finite number");
        }
        return static_cast<T>(parsed);
    }
}

template <class T>
T named(std::string_view key, std::string_view value,
        std::span<const std::pair<std::string_view, T>> names,
        std::optional<std::string_view> text = std::nullopt) {
    const std::string_view needle = text.value_or(value);
    std::string wanted = "must be one of";
    for (const auto& [name, choice] : names) {
        if (needle == name) return choice;
        wanted += ' ';
        wanted += name;
    }
    fail(key, value, wanted);
}

template <class T, std::size_t N>
T named(std::string_view key, std::string_view value,
        const std::array<std::pair<std::string_view, T>, N>& names,
        std::optional<std::string_view> text = std::nullopt) {
    return named<T>(key, value, std::span<const std::pair<std::string_view, T>>(names), text);
}

template <class T, std::size_t N>
T named(std::string_view key, std::string_view value,
        const std::pair<std::string_view, T> (&names)[N],
        std::optional<std::string_view> text = std::nullopt) {
    return named<T>(key, value, std::span<const std::pair<std::string_view, T>>(names), text);
}

template <class T>
constexpr std::string_view name_of(
    std::span<const std::pair<std::string_view, T>> names, T choice) noexcept {
    for (const auto& [name, known] : names) {
        if (known == choice) return name;
    }
    return "unknown";
}

template <class T, std::size_t N>
constexpr std::string_view name_of(
    const std::array<std::pair<std::string_view, T>, N>& names, T choice) noexcept {
    return name_of<T>(std::span<const std::pair<std::string_view, T>>(names), choice);
}

template <class T, std::size_t N>
constexpr std::string_view name_of(
    const std::pair<std::string_view, T> (&names)[N], T choice) noexcept {
    return name_of<T>(std::span<const std::pair<std::string_view, T>>(names), choice);
}

inline std::optional<std::size_t> try_bytes(std::string_view raw) {
    const std::string lower = ascii_lower(trim_ascii(raw));
    if (lower.empty()) return std::nullopt;

    char* end = nullptr;
    const double val = std::strtod(lower.c_str(), &end);
    if (end == lower.c_str() || !std::isfinite(val) || val < 0.0) return std::nullopt;

    const std::string_view suffix = trim_ascii(std::string_view(end));
    std::size_t scale = 1;
    if (suffix.empty() || suffix == "b") {
        scale = 1;
    } else if (suffix == "k" || suffix == "kb" || suffix == "kib") {
        scale = std::size_t{1} << 10;
    } else if (suffix == "m" || suffix == "mb" || suffix == "mib") {
        scale = std::size_t{1} << 20;
    } else if (suffix == "g" || suffix == "gb" || suffix == "gib") {
        scale = std::size_t{1} << 30;
    } else if (suffix == "t" || suffix == "tb" || suffix == "tib") {
        scale = std::size_t{1} << 40;
    } else {
        return std::nullopt;
    }

    const double scaled = val * static_cast<double>(scale);
    if (!std::isfinite(scaled) ||
        scaled >= static_cast<double>(std::numeric_limits<std::size_t>::max())) {
        return std::nullopt;
    }
    return static_cast<std::size_t>(scaled);
}

inline std::size_t bytes(std::string_view key, std::string_view value) {
    const std::optional<std::size_t> parsed = try_bytes(value);
    if (!parsed) fail(key, value, "expected non-negative byte size (e.g. 512M, 24G, 1.5GiB)");
    return *parsed;
}

inline std::size_t bytes(std::string_view value) { return bytes("bytes", value); }

}  // namespace seppia::parse
