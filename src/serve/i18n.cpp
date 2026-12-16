#include "serve/i18n.h"

#include "core/parse.h"
#include "serve/web_i18n.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::serve {
namespace {

constexpr std::size_t k_locale_count = detail::k_compiled_locales.size();

const std::array<LocaleInfo, k_locale_count>& locale_table() noexcept {
    static const auto k_table = [] {
        std::array<LocaleInfo, k_locale_count> out{};
        for (std::size_t i = 0; i < k_locale_count; ++i) {
            out[i] = LocaleInfo{detail::k_compiled_locales[i].code,
                                detail::k_compiled_locales[i].native_name};
        }
        return out;
    }();
    return k_table;
}

const detail::CompiledLocale* find_compiled(std::string_view code) noexcept {
    for (const auto& entry : detail::k_compiled_locales) {
        if (parse::iequals_ascii(entry.code, code)) return &entry;
    }
    return nullptr;
}

std::string_view normalize_lang_tag(std::string_view raw) noexcept {
    const std::string_view t = parse::trim_ascii(raw);
    if (t.empty()) return {};
    if (const auto* exact = find_compiled(t)) return exact->code;

    std::string norm;
    norm.reserve(t.size());
    for (const char c : t) norm.push_back(c == '_' ? '-' : c);
    if (const auto* exact = find_compiled(norm)) return exact->code;

    const std::string low = parse::ascii_lower(norm);
    if (low == "zh-hant" || low.starts_with("zh-hant-") || low == "zh-tw" || low == "zh-hk" ||
        low == "zh-mo") {
        if (const auto* zh = find_compiled("zh-TW")) return zh->code;
    }
    if (low == "zh" || low == "zh-hans" || low.starts_with("zh-hans-") || low == "zh-cn" ||
        low == "zh-sg") {
        if (const auto* zh = find_compiled("zh-CN")) return zh->code;
    }
    const std::size_t dash = low.find('-');
    const std::string_view base = dash == std::string::npos ? std::string_view(low)
                                                            : std::string_view(low).substr(0, dash);
    if (const auto* primary = find_compiled(base)) return primary->code;
    return {};
}

std::string_view extract_cookie_lang(std::string_view cookie_header) noexcept {
    std::size_t pos = 0;
    while (pos < cookie_header.size()) {
        const std::size_t semi = cookie_header.find(';', pos);
        const std::string_view part = parse::trim_ascii(
            semi == std::string_view::npos ? cookie_header.substr(pos)
                                           : cookie_header.substr(pos, semi - pos));
        const std::size_t eq = part.find('=');
        if (eq != std::string_view::npos) {
            const std::string_view name = parse::trim_ascii(part.substr(0, eq));
            if (name == "seppia_lang") {
                return parse::trim_ascii(part.substr(eq + 1));
            }
        }
        if (semi == std::string_view::npos) break;
        pos = semi + 1;
    }
    return {};
}

std::string_view negotiate_accept_language(std::string_view header) noexcept {
    if (header.empty()) return {};
    std::string_view best_code;
    double best_q = -1.0;

    std::size_t pos = 0;
    while (pos < header.size()) {
        const std::size_t comma = header.find(',', pos);
        const std::string_view item = parse::trim_ascii(
            comma == std::string_view::npos ? header.substr(pos)
                                            : header.substr(pos, comma - pos));
        if (!item.empty()) {
            const std::size_t semi = item.find(';');
            const std::string_view tag =
                parse::trim_ascii(semi == std::string_view::npos ? item : item.substr(0, semi));
            double q = 1.0;
            if (semi != std::string_view::npos) {
                std::string_view params = item.substr(semi + 1);
                std::size_t ppos = 0;
                while (ppos < params.size()) {
                    const std::size_t next = params.find(';', ppos);
                    const std::string_view kv = parse::trim_ascii(
                        next == std::string_view::npos ? params.substr(ppos)
                                                       : params.substr(ppos, next - ppos));
                    if (kv.size() >= 2 && (kv[0] == 'q' || kv[0] == 'Q') && kv[1] == '=') {
                        const std::string qstr(parse::trim_ascii(kv.substr(2)));
                        char* end = nullptr;
                        const double parsed = std::strtod(qstr.c_str(), &end);
                        if (end != qstr.c_str() && *end == '\0' && parsed >= 0.0 && parsed <= 1.0) {
                            q = parsed;
                        } else {
                            q = 0.0;
                        }
                    }
                    if (next == std::string_view::npos) break;
                    ppos = next + 1;
                }
            }
            if (q > 0.0) {
                const std::string_view matched = normalize_lang_tag(tag);
                if (!matched.empty() && q > best_q) {
                    best_q = q;
                    best_code = matched;
                }
            }
        }
        if (comma == std::string_view::npos) break;
        pos = comma + 1;
    }
    return best_code;
}

std::string escape_for_script_tag(std::string_view raw) {
    std::string out;
    out.reserve(raw.size() + 16);
    for (std::size_t i = 0; i < raw.size(); ++i) {
        if (raw[i] == '<' && i + 1 < raw.size() && raw[i + 1] == '/') {
            out += "<\\/";
            ++i;
        } else if (raw[i] == '<' && i + 3 < raw.size() && raw[i + 1] == '!' &&
                   raw[i + 2] == '-' && raw[i + 3] == '-') {
            out += "<\\!--";
            i += 3;
        } else {
            out.push_back(raw[i]);
        }
    }
    return out;
}

}  // namespace

std::span<const LocaleInfo> supported_locales() noexcept { return locale_table(); }

std::string_view match_locale(std::string_view raw) noexcept { return normalize_lang_tag(raw); }

const HudLabels& hud_labels(std::string_view locale) noexcept {
    const std::string_view code = normalize_lang_tag(locale);
    if (const auto* entry = find_compiled(code)) return entry->hud;
    return detail::k_compiled_locales[0].hud;
}

std::string_view locale_json_pack(std::string_view locale) noexcept {
    const std::string_view code = normalize_lang_tag(locale);
    if (const auto* entry = find_compiled(code)) return entry->json_pack;
    return detail::k_compiled_locales[0].json_pack;
}

std::string_view extract_query_param(std::string_view query, std::string_view key) noexcept {
    std::size_t pos = 0;
    while (pos < query.size()) {
        const std::size_t amp = query.find('&', pos);
        const std::string_view pair =
            amp == std::string_view::npos ? query.substr(pos) : query.substr(pos, amp - pos);
        const std::size_t eq = pair.find('=');
        if (eq != std::string_view::npos && pair.substr(0, eq) == key) {
            return pair.substr(eq + 1);
        }
        if (amp == std::string_view::npos) break;
        pos = amp + 1;
    }
    return {};
}

std::string_view resolve_locale(std::string_view query_lang, std::string_view cookie_header,
                                std::string_view accept_language,
                                std::string_view default_lang) noexcept {
    if (const std::string_view q = normalize_lang_tag(query_lang); !q.empty()) return q;
    if (const std::string_view c = normalize_lang_tag(extract_cookie_lang(cookie_header));
        !c.empty()) {
        return c;
    }
    if (const std::string_view a = negotiate_accept_language(accept_language); !a.empty()) {
        return a;
    }
    if (!parse::iequals_ascii(parse::trim_ascii(default_lang), "auto")) {
        if (const std::string_view d = normalize_lang_tag(default_lang); !d.empty()) return d;
    }
    return detail::k_compiled_locales[0].code;
}

std::string render_localized_html(std::string_view html_template, std::string_view locale,
                                  bool read_only) {
    const std::string_view resolved =
        normalize_lang_tag(locale).empty() ? detail::k_compiled_locales[0].code
                                           : normalize_lang_tag(locale);
    const std::string_view pack = locale_json_pack(resolved);

    std::string locales_json = "[";
    for (std::size_t i = 0; i < k_locale_count; ++i) {
        if (i > 0) locales_json += ',';
        locales_json += "{\"code\":\"";
        locales_json += detail::k_compiled_locales[i].code;
        locales_json += "\",\"name\":\"";
        locales_json += detail::k_compiled_locales[i].native_name;
        locales_json += "\"}";
    }
    locales_json += ']';

    std::string boot = "<script>window.__SEPPIA_I18N__={\"locale\":\"";
    boot += resolved;
    boot += "\",\"readOnly\":";
    boot += read_only ? "true" : "false";
    boot += ",\"locales\":";
    boot += escape_for_script_tag(locales_json);
    boot += ",\"pack\":";
    boot += escape_for_script_tag(pack);
    boot += "};</script>";

    std::string out(html_template);
    static constexpr std::string_view k_slot = "<!--SEPPIA_I18N-->";
    if (const std::size_t pos = out.find(k_slot); pos != std::string::npos) {
        out.replace(pos, k_slot.size(), boot);
    } else if (const std::size_t head = out.find("</head>"); head != std::string::npos) {
        out.insert(head, boot);
    } else {
        out.insert(0, boot);
    }
    static constexpr std::string_view k_html_lang = "<html lang=\"en\"";
    if (const std::size_t hpos = out.find(k_html_lang); hpos != std::string::npos) {
        out.replace(hpos, k_html_lang.size(), "<html lang=\"" + std::string(resolved) + "\"");
    }
    return out;
}

}  // namespace seppia::serve
