#pragma once

#include "models/inkling2/prompt_format.h"
#include "test_chat_format.h"

#include <array>
#include <string_view>

namespace seppia::test {

inline constexpr std::array<std::string_view, 14> k_inkling2_specials = {
    models::inkling2::k_endoftext,
    models::inkling2::k_message_user,
    models::inkling2::k_message_model,
    models::inkling2::k_message_system,
    models::inkling2::k_message_tool,
    models::inkling2::k_content_text,
    models::inkling2::k_content_image,
    models::inkling2::k_image_placeholder,
    models::inkling2::k_end_sampling,
    models::inkling2::k_content_thinking,
    models::inkling2::k_end_message,
    models::inkling2::k_content_tool_error,
    models::inkling2::k_content_invoke_tool_json,
    models::inkling2::k_content_invoke_tool_text,
};

inline text::ChatFormat make_inkling2_chat_format(std::string_view chat_template) {
    return make_chat_format(k_inkling2_specials, chat_template, models::inkling2::chat_dialect());
}

inline text::ChatFormat make_inkling2_test_format() {
    constexpr std::string_view k_tmpl =
        "{%- for m in messages -%}"
        "{%- if m.role == 'system' -%}"
        "<|message_system|><|content_text|>{{ m.content }}<|end_message|>"
        "{%- elif m.role == 'user' -%}"
        "<|message_user|>"
        "{%- if m.content is string -%}<|content_text|>{{ m.content }}"
        "{%- else -%}{%- for p in m.content -%}"
        "{%- if p.type == 'text' -%}<|content_text|>{{ p.text }}"
        "{%- elif p.type == 'image_url' -%}<|content_image|><|unused_200054|>"
        "{%- endif -%}{%- endfor -%}{%- endif -%}"
        "<|end_message|>"
        "{%- elif m.role == 'assistant' -%}"
        "<|message_model|><|content_text|>{{ m.content }}<|end_message|>"
        "{%- endif -%}"
        "{%- endfor -%}"
        "{%- if add_generation_prompt -%}"
        "{%- if not enable_thinking -%}<|message_model|><|content_text|>{%- endif -%}"
        "{%- endif -%}";
    return make_inkling2_chat_format(k_tmpl);
}

}
