#include "serve/admin_ui.h"
#include "serve/i18n.h"
#include "serve/web_ui.h"
#include "test_support.h"

#include <nlohmann/json.hpp>

#include <string>
#include <string_view>

namespace {

using namespace seppia::serve;
using Json = nlohmann::json;

void test_locale_matching_and_precedence() {
    const auto locs = supported_locales();
    SEPPIA_TEST_EQ(locs.size(), std::size_t{8});

    SEPPIA_TEST_EQ(match_locale("en"), std::string_view("en"));
    SEPPIA_TEST_EQ(match_locale("EN-us"), std::string_view("en"));
    SEPPIA_TEST_EQ(match_locale("zh-CN"), std::string_view("zh-CN"));
    SEPPIA_TEST_EQ(match_locale("zh-Hans"), std::string_view("zh-CN"));
    SEPPIA_TEST_EQ(match_locale("zh-Hant"), std::string_view("zh-TW"));
    SEPPIA_TEST_EQ(match_locale("zh-HK"), std::string_view("zh-TW"));
    SEPPIA_TEST_EQ(match_locale("ja-JP"), std::string_view("ja"));
    SEPPIA_TEST_EQ(match_locale("ko-KR"), std::string_view("ko"));
    SEPPIA_TEST_EQ(match_locale("fr-FR"), std::string_view("fr"));
    SEPPIA_TEST_EQ(match_locale("de-DE"), std::string_view("de"));
    SEPPIA_TEST_EQ(match_locale("es-MX"), std::string_view("es"));
    SEPPIA_TEST_CHECK(match_locale("xx-BOGUS").empty());

    SEPPIA_TEST_EQ(resolve_locale("ja", "seppia_lang=fr", "de-DE,de;q=0.9", "en"),
                   std::string_view("ja"));
    SEPPIA_TEST_EQ(resolve_locale("", "foo=1; seppia_lang=fr", "de-DE,de;q=0.9", "en"),
                   std::string_view("fr"));
    SEPPIA_TEST_EQ(resolve_locale("", "", "en-US;q=0.5, ko-KR;q=0.9, ja;q=0.7", "en"),
                   std::string_view("ko"));
    SEPPIA_TEST_EQ(resolve_locale("bad", "seppia_lang=bad", "zz-ZZ", "es"),
                   std::string_view("es"));
    SEPPIA_TEST_EQ(resolve_locale("<script>alert(1)</script>", "", "", "en"),
                   std::string_view("en"));
}

void test_packs_hud_labels_and_html_injection() {
    for (const LocaleInfo& loc : supported_locales()) {
        const std::string_view pack_raw = locale_json_pack(loc.code);
        const Json parsed = Json::parse(pack_raw);
        SEPPIA_TEST_CHECK(parsed.is_object() && parsed.contains("name") &&
                          parsed.contains("chat") && parsed.contains("admin") &&
                          parsed.contains("hud"));

        const HudLabels& lbl = hud_labels(loc.code);
        SEPPIA_TEST_CHECK(!lbl.idle.empty());
        SEPPIA_TEST_CHECK(!lbl.waiting.empty());
        SEPPIA_TEST_CHECK(!lbl.requests.empty());
        SEPPIA_TEST_CHECK(!lbl.finish.empty());
    }

    const std::string rendered = render_localized_html(k_admin_ui_html, "ja", true);
    SEPPIA_TEST_CHECK(rendered.find("<html lang=\"ja\"") != std::string::npos);
    SEPPIA_TEST_CHECK(rendered.find("\"locale\":\"ja\"") != std::string::npos);
    SEPPIA_TEST_CHECK(rendered.find("window.__SEPPIA_I18N__=") != std::string::npos);
    SEPPIA_TEST_CHECK(rendered.find("\"readOnly\":true") != std::string::npos);
    SEPPIA_TEST_CHECK(rendered.find("<!--SEPPIA_I18N-->") == std::string::npos);

    SEPPIA_TEST_CHECK(k_admin_ui_html.size() <= std::size_t{45} * 1024);
    SEPPIA_TEST_CHECK(k_web_ui_html.find("fonts.googleapis.com") == std::string_view::npos);
    SEPPIA_TEST_CHECK(k_web_ui_html.find("fonts.gstatic.com") == std::string_view::npos);
    SEPPIA_TEST_CHECK(k_admin_ui_html.find("fonts.googleapis.com") == std::string_view::npos);
}

}  // namespace

int main() {
    return seppia::test::run("serve_i18n", [] {
        test_locale_matching_and_precedence();
        test_packs_hud_labels_and_html_injection();
    });
}
