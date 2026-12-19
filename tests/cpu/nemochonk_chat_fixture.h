#pragma once

#include "models/nemochonk/prompt.h"
#include "test_chat_format.h"

#include <array>
#include <string_view>

namespace seppia::test {

inline constexpr std::array<std::string_view, 22> k_nemochonk_specials = {
    "<unk>",           "<s>",              "</s>",              "[INST]",
    "[/INST]",         "[AVAILABLE_TOOLS]","[/AVAILABLE_TOOLS]","[TOOL_RESULTS]",
    "[/TOOL_RESULTS]", "[TOOL_CALLS]",     "[IMG]",             "<pad>",
    "[IMG_BREAK]",     "[IMG_END]",        "[SYSTEM_PROMPT]",   "[/SYSTEM_PROMPT]",
    "[ARGS]",          "[CALL_ID]",        "[THINK]",           "[/THINK]",
    "[MODEL_SETTINGS]","[/MODEL_SETTINGS]",
};

inline text::ChatFormat make_nemochonk_chat_format() {
    const text::ChatDialect& dial = models::nemochonk::chat_dialect();
    return make_chat_format(k_nemochonk_specials, dial.fallback_template, dial);
}

}  // namespace seppia::test
