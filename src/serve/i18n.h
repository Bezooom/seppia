#pragma once

#include <span>
#include <string>
#include <string_view>
#include <type_traits>

namespace seppia::serve {

struct LocaleInfo {
    std::string_view code;
    std::string_view native_name;
};

struct HudLabels {
    std::string_view idle;
    std::string_view waiting;
    std::string_view prefill;
    std::string_view decode;
    std::string_view cache;
    std::string_view requests;
    std::string_view median;
    std::string_view truncated;
    std::string_view cancelled;
    std::string_view time;
    std::string_view prompt;
    std::string_view out;
    std::string_view accept;
    std::string_view ttft;
    std::string_view finish;
};

static_assert(std::is_trivially_copyable_v<LocaleInfo> && !std::is_polymorphic_v<LocaleInfo>);
static_assert(std::is_trivially_copyable_v<HudLabels> && !std::is_polymorphic_v<HudLabels>);

std::span<const LocaleInfo> supported_locales() noexcept;
std::string_view match_locale(std::string_view raw) noexcept;
const HudLabels& hud_labels(std::string_view locale) noexcept;
std::string_view locale_json_pack(std::string_view locale) noexcept;

std::string_view resolve_locale(std::string_view query_lang, std::string_view cookie_header,
                                std::string_view accept_language,
                                std::string_view default_lang = "en") noexcept;

std::string_view extract_query_param(std::string_view query, std::string_view key) noexcept;

std::string render_localized_html(std::string_view html_template, std::string_view locale,
                                  bool read_only = false);

}  // namespace seppia::serve
