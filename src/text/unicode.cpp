#include "text/unicode.h"

#include <utf8proc/utf8proc.h>

#include <cstdlib>
#include <memory>
#include <stdexcept>

namespace seppia::text::unicode {

namespace {

constexpr std::string_view k_replacement = "\xEF\xBF\xBD";

bool decode_utf8_step(const unsigned char* s, std::size_t n, std::size_t i, std::size_t& next_out) noexcept {
    const unsigned char b = s[i];
    if (b < 0x80) {
        next_out = i + 1;
        return true;
    }
    int width = 0;
    unsigned char lo = 0x80;
    unsigned char hi = 0xBF;
    if (b >= 0xC2 && b <= 0xDF) {
        width = 2;
    } else if (b == 0xE0) {
        width = 3;
        lo = 0xA0;
    } else if ((b >= 0xE1 && b <= 0xEC) || b == 0xEE || b == 0xEF) {
        width = 3;
    } else if (b == 0xED) {
        width = 3;
        hi = 0x9F;
    } else if (b == 0xF0) {
        width = 4;
        lo = 0x90;
    } else if (b >= 0xF1 && b <= 0xF3) {
        width = 4;
    } else if (b == 0xF4) {
        width = 4;
        hi = 0x8F;
    }
    if (width == 0) {
        next_out = i + 1;
        return false;
    }
    std::size_t j = i + 1;
    for (int k = 1; k < width; ++k, ++j) {
        const unsigned char lower = k == 1 ? lo : 0x80;
        const unsigned char upper = k == 1 ? hi : 0xBF;
        if (j >= n || s[j] < lower || s[j] > upper) {
            next_out = j;
            return false;
        }
    }
    next_out = j;
    return true;
}

}  // namespace

CodepointSpan utf8_codepoint_at(std::string_view text, std::size_t offset, std::string_view context) {
    if (offset >= text.size()) {
        throw std::out_of_range("UTF-8 codepoint offset exceeds " + std::string(context));
    }
    utf8proc_int32_t codepoint = 0;
    const utf8proc_ssize_t length =
        utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t*>(text.data() + offset),
                         static_cast<utf8proc_ssize_t>(text.size() - offset), &codepoint);
    if (length < 0) {
        throw std::invalid_argument("invalid UTF-8 in " + std::string(context) + ": " + utf8proc_errmsg(length));
    }
    if (length == 0) throw std::invalid_argument("truncated UTF-8 sequence in " + std::string(context));
    return CodepointSpan{codepoint, offset, static_cast<std::size_t>(length)};
}

std::vector<CodepointSpan> utf8_codepoints(std::string_view text, std::string_view context) {
    std::vector<CodepointSpan> codepoints;
    codepoints.reserve(text.size());
    for (std::size_t offset = 0; offset < text.size();) {
        const CodepointSpan codepoint = utf8_codepoint_at(text, offset, context);
        codepoints.push_back(codepoint);
        offset += codepoint.length;
    }
    return codepoints;
}

void append_utf8(std::string& out, std::int32_t cp) {
    const auto u = static_cast<std::uint32_t>(cp);
    if (u < 0x80) {
        out.push_back(static_cast<char>(u));
    } else if (u < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (u >> 6)));
        out.push_back(static_cast<char>(0x80 | (u & 0x3F)));
    } else if (u < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (u >> 12)));
        out.push_back(static_cast<char>(0x80 | ((u >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (u & 0x3F)));
    } else if (u < 0x110000) {
        out.push_back(static_cast<char>(0xF0 | (u >> 18)));
        out.push_back(static_cast<char>(0x80 | ((u >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((u >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (u & 0x3F)));
    } else {
        throw std::invalid_argument("invalid Unicode codepoint");
    }
}

std::string codepoint_to_utf8(std::int32_t codepoint) {
    std::string out;
    append_utf8(out, codepoint);
    return out;
}

bool is_valid_utf8(std::string_view bytes) noexcept {
    const auto* s = reinterpret_cast<const unsigned char*>(bytes.data());
    const std::size_t n = bytes.size();
    for (std::size_t i = 0; i < n;) {
        std::size_t next = 0;
        if (!decode_utf8_step(s, n, i, next)) return false;
        i = next;
    }
    return true;
}

std::string utf8_lossy(std::string_view bytes) {
    std::string out;
    out.reserve(bytes.size());
    const auto* s = reinterpret_cast<const unsigned char*>(bytes.data());
    const std::size_t n = bytes.size();
    for (std::size_t i = 0; i < n;) {
        std::size_t next = 0;
        if (decode_utf8_step(s, n, i, next)) {
            out.append(bytes.data() + i, next - i);
        } else {
            out += k_replacement;
        }
        i = next;
    }
    return out;
}

std::size_t utf8_length(std::string_view text) noexcept {
    std::size_t count = 0;
    for (const char c : text) count += (static_cast<unsigned char>(c) & 0xC0) != 0x80;
    return count;
}

std::size_t utf8_offset(std::string_view text, std::size_t index) noexcept {
    std::size_t seen = 0;
    for (std::size_t i = 0; i < text.size(); ++i) {
        if ((static_cast<unsigned char>(text[i]) & 0xC0) != 0x80) {
            if (seen == index) return i;
            ++seen;
        }
    }
    return text.size();
}

bool is_decimal(std::int32_t codepoint) noexcept {
    return utf8proc_category(codepoint) == UTF8PROC_CATEGORY_ND;
}

bool is_regex_space(std::int32_t codepoint) noexcept {
    if ((codepoint >= 0x09 && codepoint <= 0x0D) || codepoint == 0x20 || codepoint == 0x85) return true;
    if (codepoint < 0x80) return false;
    switch (utf8proc_category(codepoint)) {
        case UTF8PROC_CATEGORY_ZS:
        case UTF8PROC_CATEGORY_ZL:
        case UTF8PROC_CATEGORY_ZP:
            return true;
        default:
            return false;
    }
}

bool is_py_space(std::int32_t codepoint) noexcept {
    return (codepoint >= 0x1C && codepoint <= 0x1F) || is_regex_space(codepoint);
}

bool is_py_printable(std::int32_t codepoint) noexcept {
    if (codepoint == ' ') return true;
    switch (utf8proc_category(codepoint)) {
        case UTF8PROC_CATEGORY_CC:
        case UTF8PROC_CATEGORY_CF:
        case UTF8PROC_CATEGORY_CS:
        case UTF8PROC_CATEGORY_CO:
        case UTF8PROC_CATEGORY_CN:
        case UTF8PROC_CATEGORY_ZL:
        case UTF8PROC_CATEGORY_ZP:
        case UTF8PROC_CATEGORY_ZS:
            return false;
        default:
            return true;
    }
}

int decimal_value(std::int32_t codepoint) noexcept {
    if (codepoint >= '0' && codepoint <= '9') return codepoint - '0';
    if (!is_decimal(codepoint)) return -1;
    std::int32_t start = codepoint;
    while (start > 0 && is_decimal(start - 1)) --start;
    return (codepoint - start) % 10;
}

std::string_view py_strip(std::string_view text) {
    text = py_rstrip(text);
    std::size_t begin = 0;
    while (begin < text.size()) {
        const CodepointSpan cp = utf8_codepoint_at(text, begin, "string");
        if (!is_py_space(cp.value)) break;
        begin += cp.length;
    }
    return text.substr(begin);
}

std::string_view py_rstrip(std::string_view text) {
    std::size_t end = text.size();
    while (end > 0) {
        std::size_t begin = end - 1;
        while (begin > 0 && (static_cast<unsigned char>(text[begin]) & 0xC0) == 0x80) --begin;
        const CodepointSpan cp = utf8_codepoint_at(text, begin, "string");
        if (!is_py_space(cp.value)) break;
        end = begin;
    }
    return text.substr(0, end);
}

std::string py_lower(std::string_view text) {
    std::string out;
    out.reserve(text.size());
    for (std::size_t offset = 0; offset < text.size();) {
        const CodepointSpan cp = utf8_codepoint_at(text, offset, "string");
        offset += cp.length;
        if (cp.value == 0x130) {
            out += "i\xCC\x87";
            continue;
        }
        append_utf8(out, utf8proc_tolower(cp.value));
    }
    return out;
}

std::string normalize_nfc(std::string_view raw_utf8) {
    if (raw_utf8.empty()) return {};
    bool ascii = true;
    for (unsigned char ch : raw_utf8) {
        if (ch >= 0x80u) {
            ascii = false;
            break;
        }
    }
    if (ascii || !is_valid_utf8(raw_utf8)) return std::string(raw_utf8);
    utf8proc_uint8_t* raw = nullptr;
    const utf8proc_ssize_t len = utf8proc_map(
        reinterpret_cast<const utf8proc_uint8_t*>(raw_utf8.data()),
        static_cast<utf8proc_ssize_t>(raw_utf8.size()), &raw,
        static_cast<utf8proc_option_t>(UTF8PROC_STABLE | UTF8PROC_COMPOSE));
    std::unique_ptr<utf8proc_uint8_t, decltype(&std::free)> guard(raw, &std::free);
    if (len < 0 || raw == nullptr) return std::string(raw_utf8);
    return std::string(reinterpret_cast<const char*>(raw), static_cast<std::size_t>(len));
}

std::string normalize_ngram_key(std::string_view raw_utf8) {
    if (raw_utf8.empty()) return {};
    if (!is_valid_utf8(raw_utf8) || raw_utf8.find(k_replacement) != std::string_view::npos) {
        return std::string(raw_utf8);
    }

    auto map_utf8 = [](std::string_view src, utf8proc_option_t opts) -> std::string {
        utf8proc_uint8_t* raw = nullptr;
        const utf8proc_ssize_t len = utf8proc_map(
            reinterpret_cast<const utf8proc_uint8_t*>(src.data()),
            static_cast<utf8proc_ssize_t>(src.size()), &raw, opts);
        std::unique_ptr<utf8proc_uint8_t, decltype(&std::free)> guard(raw, &std::free);
        if (len < 0 || raw == nullptr) return std::string(src);
        return std::string(reinterpret_cast<const char*>(raw), static_cast<std::size_t>(len));
    };

    const std::string nfkc =
        map_utf8(raw_utf8, static_cast<utf8proc_option_t>(UTF8PROC_STABLE | UTF8PROC_COMPAT |
                                                          UTF8PROC_COMPOSE));
    const std::string nfd =
        map_utf8(nfkc, static_cast<utf8proc_option_t>(UTF8PROC_STABLE | UTF8PROC_DECOMPOSE));

    std::string stripped_lower;
    stripped_lower.reserve(nfd.size());
    for (std::size_t off = 0; off < nfd.size();) {
        const CodepointSpan cp = utf8_codepoint_at(nfd, off, "normalize_ngram_key");
        off += cp.length;
        const auto cat = utf8proc_category(cp.value);
        if (cat == UTF8PROC_CATEGORY_MN || cat == UTF8PROC_CATEGORY_MC ||
            cat == UTF8PROC_CATEGORY_ME) {
            continue;
        }
        append_utf8(stripped_lower, utf8proc_tolower(cp.value));
    }

    std::string collapsed;
    collapsed.reserve(stripped_lower.size());
    bool in_ws = false;
    for (const char ch : stripped_lower) {
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') {
            if (!in_ws) {
                collapsed.push_back(' ');
                in_ws = true;
            }
        } else {
            collapsed.push_back(ch);
            in_ws = false;
        }
    }

    constexpr std::string_view k_sentinel = "\xEE\x80\x80";
    if (collapsed == " ") collapsed = std::string(k_sentinel);

    const std::string_view trimmed = py_strip(collapsed);
    if (trimmed == k_sentinel) return " ";
    return std::string(trimmed);
}

}  // namespace seppia::text::unicode
