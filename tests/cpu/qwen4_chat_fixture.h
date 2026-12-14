#pragma once

#include "models/qwen4/prompt_format.h"
#include "test_chat_format.h"

#include <array>
#include <string_view>

namespace seppia::test {

inline const std::string_view k_qwen4_chat_template = models::qwen4::chat_dialect().fallback_template;

inline constexpr std::array<std::string_view, 10> k_qwen4_specials = {
    models::qwen4::k_endoftext,
    models::qwen4::k_im_start,
    models::qwen4::k_im_end,
    models::qwen4::k_think_open,
    models::qwen4::k_think_close,
    models::qwen4::k_tool_open,
    models::qwen4::k_tool_close,
    models::qwen4::k_vision_start,
    models::qwen4::k_image_pad,
    models::qwen4::k_vision_end,
};

inline text::ChatFormat make_qwen4_chat_format() {
    return make_chat_format(k_qwen4_specials, k_qwen4_chat_template, models::qwen4::chat_dialect());
}

}  // namespace seppia::test
